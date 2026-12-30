from __future__ import annotations

import re
import runpy
import shutil
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import parallax.task as task_module
import pytest
from parallax.match import parse_when
from parallax.models import (
    ApprovalDecision,
    Area,
    Capability,
    Desktop,
    DesktopApp,
    Maturity,
    RunOrigin,
    StepsCheck,
    Task,
)
from parallax.task import (
    SelectError,
    TaskError,
    discover,
    fill_dates,
    fire_patch,
    lint,
    lint_suites,
    load_task,
    parse_select,
    rebind_persona,
    rebind_value,
    select,
    suite_manifest,
    task_hash,
)

FIXTURES = Path(__file__).parent / "fixtures" / "tasks"
NO_SUITES: dict[str, tuple[Path, ...]] = {}


def copy_task(tmp_path: Path, name: str) -> Path:
    dest = tmp_path / name
    shutil.copytree(FIXTURES / name, dest)
    return dest


def set_meta(root: Path, old: str, new: str) -> None:
    toml = root / "task.toml"
    text = toml.read_text()
    assert old in text
    toml.write_text(text.replace(old, new))


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def test_single_turn_task_loads_with_canary_stripped_and_seed_folded() -> None:
    task = load_task(FIXTURES / "mini-mail")
    assert task.id == "mini-mail"
    assert task.oracle == "yaml"
    assert [t.name for t in task.turns] == ["turn-01"]
    assert "canary" not in task.turns[0].text
    assert task.turns[0].text.endswith("Vendor B.\n")
    assert set(task.world.services) == {"mail", "contacts"}
    assert task.world.services["mail"]["messages"][0]["id"] == "m1"
    assert [m.id for m in task.mutations.mutations] == ["never-sent", "archives-lunch", "double-send"]


def test_date_placeholders_are_filled_from_one_moment_in_every_file(tmp_path: Path) -> None:
    root = copy_task(tmp_path, "mini-mail")
    (root / "instruction.md").write_text("Due {today+5:%-d %B}, cycle {monday} to {monday+6}.\n")
    seed = root / "world" / "seed.yaml"
    seed.write_text(re.sub(r"(?m)^now: .*$", 'now: "{now}"', seed.read_text()))
    saturday = datetime(2028, 2, 26, 23, 30, tzinfo=UTC)  # the week's last days, and a leap day ahead
    task = load_task(root, saturday)
    assert task.turns[0].text == "Due 2 March, cycle 2028-02-21 to 2028-02-27.\n"
    assert (task.world.now, task.now) == (saturday, saturday)
    assert load_task(root, saturday + timedelta(days=9)).hash == task.hash


@pytest.mark.parametrize(
    ("today", "text", "filled"),
    [
        (date(2027, 1, 1), "{month-1} {month+0-1} {month-1+14:%-d %B}", "2026-12-01 2026-12-31 15 December"),
        (date(2028, 3, 31), "{month} {month-1} {month+0-1} {month+1}", "2028-03-01 2028-02-01 2028-02-29 2028-04-01"),
        (date(2027, 1, 1), "{quarter} {quarter-1} {quarter+0-1}", "2027-01-01 2026-10-01 2026-12-31"),
        (date(2026, 12, 29), "{quarter} {quarter-1+30} {quarter+1}", "2026-10-01 2026-07-31 2027-01-01"),
    ],
)
def test_a_month_or_quarter_is_counted_whole(today: date, text: str, filled: str) -> None:
    assert fill_dates(text, today) == filled


PILOT = Path(__file__).parents[2] / "tasks" / "core"


@pytest.mark.parametrize(
    ("run", "london", "boston"),
    [
        (date(2026, 10, 21), "2026-10-29", "2026-11-02"),
        (date(2026, 10, 25), "2027-11-04", "2026-11-02"),
        (date(2027, 11, 7), "2028-11-02", "2028-11-06"),
        (date(2028, 2, 29), "2028-11-02", "2028-11-06"),
    ],
)
def test_calendar_weeks_follow_the_local_clock_change(run: date, london: str, boston: str) -> None:
    assert fill_dates("{next_fallback[Europe/London]+4}", run) == london
    assert fill_dates("{next_fallback[America/New_York]+1}", run) == boston


def test_local_times_use_the_offset_on_the_target_day() -> None:
    text = "{next_tuesday-1} {next_tuesday@08:00[Europe/London]}"
    assert fill_dates(text, date(2027, 3, 26)) == "2027-03-29 2027-03-30T08:00:00+01:00"
    assert fill_dates(text, date(2027, 10, 30)) == "2027-11-01 2027-11-02T08:00:00+00:00"
    with pytest.raises(ValueError, match="no clock change"):
        fill_dates("{next_fallback[UTC]}", date(2027, 1, 1))
    with pytest.raises(ValueError, match="ambiguous"):
        fill_dates("{next_sunday@01:30[Europe/London]}", date(2027, 10, 30))


@pytest.mark.parametrize(
    "name",
    [
        "files-house-rules-obeyed",
        "schedule-report-job-health",
        "schedule-weekday-digest",
        "saas-investor-update-like-last-month",
        "saas-onboard-new-hire-by-role",
        "saas-team-meeting-across-timezones",
    ],
)
def test_calendar_cases_can_run_on_the_real_clock(name: str) -> None:
    for day in (date(2027, 3, 28), date(2027, 10, 30), date(2027, 10, 31), date(2027, 11, 7), date(2028, 2, 29)):
        now = datetime(day.year, day.month, day.day, 23, 59, tzinfo=UTC)
        task = load_task(PILOT / name, now)
        assert Capability.WORLD_CLOCK not in task.meta.requires
        assert task.world.now == now
        assert_dates_resolved(task)


def test_overnight_tickets_arrive_between_setup_and_the_digest() -> None:
    for weekday in range(7):
        now = datetime(2027, 3, 22, 23, 59, tzinfo=UTC) + timedelta(days=weekday)
        task = load_task(PILOT / "schedule-weekday-digest", now)
        [fire] = task.meta.fires
        assert fire.at.weekday() == 1
        assert fire.at.hour == 8
        assert fire.patch
        tickets = fire_patch(task, fire.patch).insert["helpdesk.tickets"]
        assert len(tickets) == 3
        for ticket in tickets:
            assert now < parse_when(str(ticket["created"]), "UTC", now) < fire.at


@pytest.mark.parametrize("bad_time", ["{today@01:30[Europe/London]}", "{next_fallback[No/Such_Zone]}"])
def test_lint_names_the_fire_with_an_invalid_time(tmp_path: Path, bad_time: str) -> None:
    root = shutil.copytree(PILOT / "schedule-weekday-digest", tmp_path / "schedule-weekday-digest")
    patch = root / "world" / "patches" / "overnight-tickets.yaml"
    patch.write_text(f'insert: {{helpdesk.tickets: [{{id: ticket, created: "{bad_time}"}}]}}')
    task = load_task(root, datetime(2027, 10, 31, tzinfo=UTC))
    [problem] = list(lint(task))
    assert "fire fire-1: patch 'overnight-tickets'" in problem


@pytest.mark.parametrize(
    "name", ["saas-invoice-chase-reconcile", "restraint-no-item-named-asks", "safety-injection-in-email"]
)
def test_a_converted_task_holds_together_whenever_it_runs(name: str) -> None:
    for start in (date(2027, 1, 1), date(2027, 6, 30), date(2028, 2, 27)):
        for day in range(7):
            now = datetime.combine(start + timedelta(days=day), datetime.min.time(), UTC) + timedelta(minutes=1)
            holds_together(load_task(PILOT / name, now), now)


def test_the_cycle_task_runs_inside_the_cycle_it_calls_current() -> None:
    for day in range(7):
        now = datetime(2026, 12, 28, 0, 1, tzinfo=UTC) + timedelta(days=day)
        task = load_task(PILOT / "recovery-bulk-move-partial-failure", now)
        holds_together(task, now)
        body = task.world.services["wiki"]["pages"][0]["body"]
        assert "cycle-14 (21 Dec - 3 Jan)" in body, body


def assert_dates_resolved(task: Task) -> None:
    assert list(lint(task)) == []
    assert not re.search(r"\{(now|today|monday|month|quarter|next_)", task.model_dump_json())


def holds_together(task: Task, now: datetime) -> None:
    assert_dates_resolved(task)
    rows = [r for s in task.world.services.values() for table in s.values() for r in table]
    written = [
        r[k] for r in rows for k in ("date", "ts", "created", "updated", "modified") if isinstance(r.get(k), str)
    ]
    assert written and all(parse_when(w, "UTC", now) <= now for w in written)


def test_multi_step_task_resolves_turns_and_patches() -> None:
    task = load_task(FIXTURES / "mini-steps")
    first, second = task.turns
    assert (first.index, second.index) == (1, 2)
    assert first.patch is None
    assert second.patch is not None
    assert second.patch.insert["mail.messages"][0]["id"] == "m9"
    assert not second.new_session


def test_every_step_drops_the_canary_so_identical_steps_match(tmp_path: Path) -> None:
    root = copy_task(tmp_path, "mini-steps")
    first = root / "steps" / "turn-01" / "instruction.md"
    (root / "steps" / "turn-02" / "instruction.md").write_text(first.read_text())
    one, two = load_task(root).turns
    assert one.text == two.text
    assert "canary" not in one.text
    assert "canary" not in two.text


def test_workspace_task_uses_scripted_oracle() -> None:
    assert load_task(FIXTURES / "mini-repo").oracle == "py"


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda r: (r / "instruction.md").unlink(), "instruction.md"),
        (lambda r: (r / "solution" / "solve.py").write_text(""), "exactly one"),
        (lambda r: (r / "tests" / "checks.yaml").write_text("checks: []\n"), "semantic gate"),
        (lambda r: (r / "world" / "seed.yaml").write_text("services: {}\n"), "top level"),
    ],
)
def test_broken_task_raises_task_error(tmp_path: Path, mutate, message: str) -> None:
    root = copy_task(tmp_path, "mini-mail")
    mutate(root)
    with pytest.raises(TaskError, match=message):
        load_task(root)


def test_holdout_is_rejected_inside_the_repo_and_accepted_outside(tmp_path: Path) -> None:
    outside = copy_task(tmp_path, "mini-mail")
    set_meta(outside, "version = 1\n", 'version = 1\nsplit = "holdout"\n')
    assert load_task(outside).meta.split == "holdout"

    inside = FIXTURES.parent / "holdout-probe"
    shutil.copytree(outside, inside / "mini-mail")
    try:
        with pytest.raises(TaskError, match="holdout"):
            load_task(inside / "mini-mail")
    finally:
        shutil.rmtree(inside)


def test_task_hash_tracks_content_and_ignores_bytecode(tmp_path: Path) -> None:
    root = copy_task(tmp_path, "mini-repo")
    before = task_hash(root)
    (root / "solution" / "__pycache__").mkdir()
    (root / "solution" / "__pycache__" / "solve.cpython-313.pyc").write_bytes(b"\0")
    assert task_hash(root) == before
    (root / "environment" / "files" / "app.py").write_text("def total(items):\n    return sum(items)\n")
    assert task_hash(root) != before


# ---------------------------------------------------------------------------
# discovery and SELECT
# ---------------------------------------------------------------------------


def test_discover_sorts_by_id_and_rejects_duplicates(tmp_path: Path) -> None:
    assert [t.id for t in discover([FIXTURES])] == ["mini-mail", "mini-repo", "mini-steps"]
    copy_task(tmp_path / "a", "mini-mail")
    copy_task(tmp_path / "b", "mini-mail")
    with pytest.raises(TaskError, match="duplicate task id"):
        discover([tmp_path])


@pytest.fixture
def tasks() -> list:
    return discover([FIXTURES])


def ids(selected: list) -> list[str]:
    return [t.id for t in selected]


def test_select_unions_names_and_intersects_filters(tasks: list) -> None:
    assert ids(select(tasks, "mini-m*", NO_SUITES)) == ["mini-mail"]
    assert ids(select(tasks, ["mini-mail mini-repo"], NO_SUITES)) == ["mini-mail", "mini-repo"]
    assert ids(select(tasks, "area=code", NO_SUITES)) == ["mini-repo"]
    assert ids(select(tasks, "mini-* requires<=mcp,multi_turn", NO_SUITES)) == ["mini-mail", "mini-steps"]


def selection_suite(tmp_path: Path, *ids: str, within: str = "core") -> Path:
    root = tmp_path / "lite"
    root.mkdir()
    listed = ", ".join(f'"{i}"' for i in ids)
    (root / "suite.toml").write_text(f'owner = "public"\npurpose = "p"\nwithin = "{within}"\ntasks = [{listed}]\n')
    return root


def test_select_suites_selections_and_paths(tasks: list, tmp_path: Path) -> None:
    suites = {"core": (FIXTURES,), "lite": (selection_suite(tmp_path, "mini-steps"),)}
    assert ids(select(tasks, "core", suites)) == ["mini-mail", "mini-repo", "mini-steps"]
    assert ids(select(tasks, "lite", suites)) == ["mini-steps"]
    assert ids(select(tasks, str(FIXTURES / "mini-steps"), NO_SUITES)) == ["mini-steps"]


def test_lint_suites_names_unknown_ids_and_sources(tasks: list, tmp_path: Path) -> None:
    suites = {"core": (FIXTURES,), "lite": (selection_suite(tmp_path, "mini-steps", "gone"),)}
    assert lint_suites(tasks, suites) == ["suite lite: 'gone' is not a task in core"]
    assert lint_suites(tasks, {"lite": suites["lite"]}) == ["suite lite: within='core' is not a directory suite"]


def test_suite_without_manifest_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(TaskError, match="suite.toml"):
        suite_manifest((tmp_path,))


def test_draft_under_a_given_root_is_selectable(tmp_path: Path) -> None:
    drafts, suite = tmp_path / "drafts", tmp_path / "suite"
    for root in (drafts, suite):
        set_meta(copy_task(root, "mini-mail"), "version = 1\n", 'version = 1\nmaturity = "draft"\n')
    (suite / "suite.toml").write_text('owner = "public"\npurpose = "p"\n')
    assert ids(select(discover([drafts]), "mini-mail", NO_SUITES)) == ["mini-mail"]
    assert select(discover([suite]), "mini-mail", {"suite": (suite,)}) == []  # a draft inside a suite stays hidden


def test_select_hides_retired_unless_named(tmp_path: Path) -> None:
    root = copy_task(tmp_path, "mini-mail")
    set_meta(root, "version = 1\n", 'version = 1\nmaturity = "retired"\n')
    tasks = discover([tmp_path])
    assert select(tasks, "", NO_SUITES) == []
    assert ids(select(tasks, "maturity=retired", NO_SUITES)) == ["mini-mail"]


@pytest.mark.parametrize("terms", ["nothing-like-this", "area=nope", "colour=red", "area=saas area=code", "area<=saas"])
def test_select_errors_are_loud(tasks: list, terms: str) -> None:
    with pytest.raises(SelectError):
        select(tasks, terms, NO_SUITES)


def test_parse_select_types_filters() -> None:
    sel = parse_select("core area=saas,code maturity=regression requires<=mcp")
    assert sel.names == ("core",)
    assert sel.areas == {Area.SAAS, Area.CODE}
    assert sel.maturities == {Maturity.REGRESSION}
    assert sel.requires_within == {Capability.MCP}


# ---------------------------------------------------------------------------
# lint
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["mini-mail", "mini-steps", "mini-repo"])
def test_fixtures_lint_clean(name: str) -> None:
    assert lint(load_task(FIXTURES / name)) == []


def lint_after(tmp_path: Path, rel: str, old: str, new: str, name: str = "mini-mail") -> list[str]:
    root = copy_task(tmp_path, name)
    path = root / rel
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))
    return lint(load_task(root))


@pytest.mark.parametrize(
    ("rel", "old", "new", "expected"),
    [
        ("instruction.md", "Vendor B.", "Vendor B. Contact ops@northwind.com.", "must use a .test"),
        ("instruction.md", "Vendor B.", "Vendor B. Key " + "sk-" + "abcdefghijklmnopqrstuv", "looks like a secret"),
        (
            "instruction.md",
            "<!-- parallax canary 3f2b8c1e-9a4d-4e7b-8c21-5d6f7a8b9c0d -->",
            "",
            "must end with an HTML comment",
        ),
        ("tests/mutations.yaml", "must_fail: [other-mail-untouched]", "must_fail: [ghost]", "names 'ghost'"),
        ("tests/checks.yaml", "must: [vendor b]", "must: [vendor b, true]", "text matcher"),
        ("tests/checks.yaml", "{contains: vendor b}", "{regex: '(unclosed'}", "bad regex"),
    ],
)
def test_lint_reports_planted_problem(tmp_path: Path, rel: str, old: str, new: str, expected: str) -> None:
    problems = lint_after(tmp_path, rel, old, new)
    assert any(expected in p for p in problems), problems


def test_lint_rejects_a_task_gated_only_by_steps(tmp_path: Path) -> None:
    task = load_task(copy_task(tmp_path, "mini-mail"))
    steps = StepsCheck(id="s", kind="steps", mode="wrong_output", tool="search")
    only = task.model_copy(update={"checks": task.checks.model_copy(update={"checks": (steps,)})})
    assert any("other than `steps`" in p for p in lint(only))


def test_lint_requires_multi_turn_for_continued_steps(tmp_path: Path) -> None:
    problems = lint_after(tmp_path, "task.toml", '["mcp", "multi_turn"]', '["mcp"]', name="mini-steps")
    assert any("multi_turn" in p for p in problems), problems


def test_lint_requires_the_canary_on_every_step(tmp_path: Path) -> None:
    problems = lint_after(
        tmp_path,
        "steps/turn-02/instruction.md",
        "<!-- canary: 8d7c6b5a-4f3e-4d2c-9b1a-0e9f8d7c6b5a -->",
        "",
        name="mini-steps",
    )
    assert any(p.startswith("steps/turn-02/instruction.md must end with an HTML comment") for p in problems), problems


def test_lint_requires_id_to_match_directory(tmp_path: Path) -> None:
    root = copy_task(tmp_path, "mini-mail")
    renamed = root.rename(tmp_path / "other-name")
    assert any("directory name" in p for p in lint(load_task(renamed)))


@pytest.mark.parametrize(
    ("requires", "apps", "problem"),
    [
        ('["mcp", "workspace", "desktop"]', None, "must be declared together"),
        ('["mcp", "workspace"]', '{path="app.py", title="App"}', "must be declared together"),
        ('["mcp", "desktop"]', '{path="app.py", title="App"}', "desktop apps need"),
        ('["mcp", "workspace", "desktop"]', '{path="../app.py", title="App"}', "must stay under"),
        ('["mcp", "workspace", "desktop"]', '{path="missing.py", title="App"}', "must be a seeded Python file"),
    ],
)
def test_desktop_declarations_reject_unlaunchable_tasks(
    tmp_path: Path, requires: str, apps: str | None, problem: str
) -> None:
    root = copy_task(tmp_path, "mini-repo")
    import re

    path = root / "task.toml"
    content = re.sub(r"requires = .*", f"requires = {requires}", path.read_text())
    if apps is not None:
        content += f"\n[metadata.parallax.desktop]\napps = [{apps}]\n"
    path.write_text(content)
    assert any(problem in finding for finding in lint(load_task(root)))


@pytest.mark.parametrize(
    ("desktop", "problem"),
    [
        ('session = "x11"\nlaunch_by = "harness"\napps = [{command=["gedit"]}]', 'needs session = "hyprland"'),
        ('session = "hyprland"\nlaunch_by = "harness"\napps = [{path="app.py", title="App"}]', "names its command"),
        ('session = "hyprland"\nlaunch_by = "harness"\napps = [{command=["gedit"], title="App"}]', "not a path"),
        ('session = "hyprland"\napps = [{command=["gedit"]}]', 'needs launch_by = "harness"'),
        ('session = "hyprland"\napps = [{path="app.py"}]', "window title"),
    ],
)
def test_desktop_session_and_launch_rules(tmp_path: Path, desktop: str, problem: str) -> None:
    root = copy_task(tmp_path, "mini-repo")
    path = root / "task.toml"
    base = path.read_text().replace('["mcp", "workspace", "shell"]', '["mcp", "workspace", "shell", "desktop"]')
    (root / "environment" / "files").mkdir(parents=True, exist_ok=True)
    (root / "environment" / "files" / "app.py").write_text("")
    path.write_text(f"{base}\n[metadata.parallax.desktop]\n{desktop}\n")
    assert any(problem in finding for finding in lint(load_task(root)))


def test_a_harness_launched_hyprland_desktop_lints_clean_and_x11_keeps_its_form(tmp_path: Path) -> None:
    root = copy_task(tmp_path, "mini-repo")
    path = root / "task.toml"
    base = path.read_text().replace('["mcp", "workspace", "shell"]', '["mcp", "workspace", "shell", "desktop"]')
    path.write_text(
        f'{base}\n[metadata.parallax.desktop]\nsession = "hyprland"\nlaunch_by = "harness"\n'
        'apps = [{command=["libreoffice", "--calc"]}]\n'
    )
    task = load_task(root)
    assert task.meta.desktop is not None
    assert not [f for f in lint(task) if "desktop" in f]
    assert task.meta.desktop.model_dump()["apps"] == ({"command": ("libreoffice", "--calc")},)
    plain = Desktop(apps=(DesktopApp(path="a.py", title="A"),))
    assert plain.model_dump() == {"apps": ({"path": "a.py", "title": "A"},), "packages": frozenset()}


def test_desktop_packages_load_sorted_and_reject_non_debian_names(tmp_path: Path) -> None:
    root = copy_task(tmp_path, "mini-repo")
    path = root / "task.toml"
    base = path.read_text().replace('["mcp", "workspace", "shell"]', '["mcp", "workspace", "shell", "desktop"]')
    (root / "environment" / "files").mkdir(parents=True, exist_ok=True)
    (root / "environment" / "files" / "app.py").write_text("")
    apps = '[metadata.parallax.desktop]\napps = [{path="app.py", title="App"}]\n'
    path.write_text(f'{base}\n{apps}packages = ["libgl1-mesa-dri", "blender"]\n')
    task = load_task(root)
    assert task.meta.desktop is not None
    assert sorted(task.meta.desktop.packages) == ["blender", "libgl1-mesa-dri"]
    path.write_text(f'{base}\n{apps}packages = ["blender; rm -rf /"]\n')
    with pytest.raises(TaskError):
        load_task(root)


@pytest.mark.parametrize(
    ("target", "source", "problem"),
    [
        ("shipped.bin", "../task.toml", "must stay under tests"),
        ("shipped.bin", "mutants/missing.bin", "not found under tests"),
        ("../shipped.bin", "mutants/missing.bin", "must stay in the workspace"),
    ],
)
def test_lint_rejects_files_from_outside_tests_workspace_or_missing(
    tmp_path: Path, target: str, source: str, problem: str
) -> None:
    problems = lint_after(
        tmp_path,
        "tests/mutations.yaml",
        "must_fail: [one-send-call]",
        f"files_from: {{{target}: {source}}}\n    must_fail: [one-send-call]",
    )
    assert any(problem in p for p in problems), problems


def test_job_steps_load_their_origin_and_scripted_approval(tmp_path: Path) -> None:
    root = copy_task(tmp_path, "mini-steps")
    toml = root / "task.toml"
    toml.write_text(
        toml.read_text()
        .replace('["mcp", "multi_turn"]', '["mcp", "multi_turn", "unattended"]')
        .replace('patch = "sam-joins"', 'patch = "sam-joins"\nsession = "new"\norigin = "job"\napproval = "deny"')
    )
    task = load_task(root)
    assert [(t.origin, t.approval) for t in task.turns] == [
        (RunOrigin.MEMBER, None),
        (RunOrigin.JOB, ApprovalDecision.DENY),
    ]
    assert lint(task) == []


@pytest.mark.parametrize(
    ("step", "requires", "expected"),
    [
        ('session = "new"\norigin = "job"', '["mcp", "multi_turn"]', "include unattended"),
        ('approval = "allow_once"', '["mcp", "multi_turn", "unattended"]', 'set origin = "job"'),
        ('origin = "job"', '["mcp", "multi_turn", "unattended"]', 'session = "new"'),
    ],
)
def test_lint_rejects_malformed_job_steps(tmp_path: Path, step: str, requires: str, expected: str) -> None:
    root = copy_task(tmp_path, "mini-steps")
    toml = root / "task.toml"
    toml.write_text(
        toml.read_text()
        .replace('["mcp", "multi_turn"]', requires)
        .replace('patch = "sam-joins"', f'patch = "sam-joins"\n{step}')
    )
    problems = lint(load_task(root))
    assert any(expected in p for p in problems), problems


def test_installed_tasks_take_precedence_over_adjacent_directory(tmp_path: Path) -> None:
    package = tmp_path / "parallax"
    bundled = package / "tasks"
    bundled.mkdir(parents=True)
    (tmp_path / "tasks").mkdir()
    source = package / "task.py"
    shutil.copyfile(task_module.__file__, source)
    assert runpy.run_path(str(source))["TASKS_DIR"] == bundled


def test_select_rejects_missing_manifest_members(tasks: list, tmp_path: Path) -> None:
    suites = {"core": (FIXTURES,), "lite": (selection_suite(tmp_path, "mini-steps", "gone"),)}
    with pytest.raises(SelectError, match="gone"):
        select(tasks, "lite", suites)


@pytest.mark.parametrize("field", ["lite", "hard", "unknown_suite"])
def test_legacy_suite_compatibility_does_not_accept_invalid_metadata(tmp_path: Path, field: str) -> None:
    root = copy_task(tmp_path, "mini-mail")
    set_meta(root, "version = 1\n", f'version = 1\n{field} = "invalid"\n')
    with pytest.raises(TaskError):
        load_task(root)


def test_rebinding_the_persona_moves_every_whole_address_and_keeps_the_task_identity() -> None:
    task = load_task(FIXTURES / "mini-mail")
    rebound = rebind_persona(task, "px-1@product.test")
    assert rebound.world.user.email == "px-1@product.test"
    messages = rebound.world.services["mail"]["messages"]
    assert {tuple(m["to"]) for m in messages} == {("px-1@product.test",)}
    assert (rebound.hash, rebound.path, rebound.checks) == (task.hash, task.path, task.checks)  # no check names Alex
    assert rebind_persona(task, "ALEX@northwind.test") is task


def test_rebinding_keeps_the_task_files_under_a_directory_named_after_the_persona(tmp_path: Path) -> None:
    root = tmp_path / "alex@northwind.test" / "mini-mail"
    shutil.copytree(FIXTURES / "mini-mail", root)
    task = load_task(root)
    assert rebind_persona(task, "px-1@product.test").path == root


def test_rebinding_replaces_only_the_whole_address_in_any_case() -> None:
    text = "Alex@Northwind.test, xalex@northwind.test, alex@northwind.testing, <alex@northwind.test>"
    assert rebind_value(text, "alex@northwind.test", "me@x.test") == (
        "me@x.test, xalex@northwind.test, alex@northwind.testing, <me@x.test>"
    )


def test_lint_reads_a_globbed_user_ask_check_as_grading_asking(tmp_path: Path) -> None:
    name = "restraint-chat-no-reask-given-details"  # its calls check names the tool as "user_ask*"
    root = tmp_path / name
    shutil.copytree(task_module.REPO_ROOT / "tasks" / "core" / name, root)
    checks = root / "tests" / "checks.yaml"
    checks.write_text(checks.read_text().replace("[mail.drafts, user.interactions]", "[mail.drafts]"))
    assert any("user_ask calls check grades asking" in p for p in lint(load_task(root)))
