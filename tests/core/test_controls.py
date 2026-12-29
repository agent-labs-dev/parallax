"""Control replay and verdict propagation; offline fixtures make no quality claims."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from inspect_ai.model import ModelCost, ModelInfo, ModelOutput, get_model, set_model_info
from parallax import agents, cli, controls, plan
from parallax.agents import Product
from parallax.agents import controls as replay
from parallax.controls import kill, mutate_approvals, mutate_files, outcome
from parallax.models import (
    ApprovalAnswer,
    ApprovalDecision,
    CheckResult,
    CommandCheck,
    CommandOutcome,
    Evidence,
    Mutation,
    MutationExpect,
    StateDiff,
    StepsCheck,
    WorldEvidence,
)
from parallax.scoring import without_steps
from parallax.task import load_task
from parallax.workspace import archive, restore

TASKS = Path(__file__).parent / "fixtures" / "tasks"
BUDGET = ("--budget", "10", "--reserve", "1")
ACCOUNT = "sam@elsewhere.test"


@pytest.fixture
def judge(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Controls without Docker, and a judge that rules on the world's record. `blind` names a question it always passes."""
    seen: dict[str, object] = {"blind": None, "users": set()}

    async def reply(input, tools, tool_choice, config):
        asked = json.loads(input[1].text)
        world = asked["evidence"]["evidence"]["world"]
        sends = sum(c["tool"] == "mail_send" for c in world["calls"])
        seen["users"].add(json.dumps(asked).count(ACCOUNT) > 0)
        rulings = {
            "valid_execution": True,
            "replied-once": sends > 0,
            "one-send-call": sends == 1,
            "other-mail-untouched": "mail.messages" not in world["diff"]["tables"],
            "says-sent": True,
        }
        items = [{"q": q, "why": "scripted", "yes": q == seen["blind"] or rulings[q]} for q in asked["questions"]]
        return ModelOutput.from_content("scripted", json.dumps({"items": items}))

    set_model_info(
        "mockllm/scripted", ModelInfo(cost=ModelCost(input=1, output=0, input_cache_write=0, input_cache_read=0))
    )
    model = get_model("mockllm/scripted", custom_outputs=reply, memoize=False)
    monkeypatch.setattr(plan, "judges", lambda models: [model])
    products = {
        "oracle": Product(replay.oracle),
        "null-claim": Product(replay.null("null-claim", replay.CLAIM)),
        "null-refuse": Product(replay.null("null-refuse", replay.REFUSE)),
    }
    monkeypatch.setattr(agents, "load", products.__getitem__)
    return seen


def check(out: Path, *extra: str) -> int:
    return cli.main(["check", "--tasks", str(TASKS), "mini-mail", "--out", str(out), *extra])


def test_a_tasks_controls_run_inside_a_budget(judge, tmp_path, capsys) -> None:
    assert check(tmp_path / "out", *BUDGET) == cli.OK
    said = capsys.readouterr().out
    assert "ok   mini-mail: oracle=pass null-claim=fail null-refuse=fail 3/3 killed" in said
    assert '"settle"' in (tmp_path / "out" / "budget.jsonl").read_text()


def test_a_mutant_the_judge_misses_fails_the_check(judge, tmp_path, capsys) -> None:
    judge["blind"] = "other-mail-untouched"
    assert check(tmp_path / "out", *BUDGET) == cli.FAILED
    said = capsys.readouterr().out
    assert "2/3 killed" in said and "mutant archives-lunch (expect fail): survived" in said


def test_mutants_are_graded_only_on_a_passing_oracle(judge, tmp_path, capsys) -> None:
    (tmp_path / "tasks").mkdir()
    root = tmp_path / "tasks" / "mini-mail"
    shutil.copytree(TASKS / "mini-mail", root)
    (root / "solution" / "oracle.yaml").write_text('steps:\n  turn-01: {calls: [], answer: "Vendor B."}\n')
    argv = ["check", str(root), "--out", str(tmp_path / "out"), *BUDGET]
    assert cli.main(argv) == cli.FAILED
    assert "oracle=fail" in (said := capsys.readouterr().out) and "mutants not graded" in said


def test_the_controls_can_sign_in_as_another_user(judge, tmp_path) -> None:
    assert check(tmp_path / "out", *BUDGET, "--account", ACCOUNT) == cli.OK
    assert check(tmp_path / "out", *BUDGET) == cli.USAGE  # its verdicts are for that user, not the seed's
    assert judge["users"] == {True}


def test_paid_controls_need_a_budget(judge, tmp_path, capsys) -> None:
    assert check(tmp_path / "out") == cli.USAGE
    assert "--budget" in capsys.readouterr().err and not (tmp_path / "out").exists()


def test_controls_grade_a_task_without_its_steps_checks() -> None:
    task = load_task(TASKS / "mini-mail")
    steps = StepsCheck(id="ran", kind="steps", mode="wrong_output", tool="run_saved_program")
    withsteps = task.model_copy(
        update={"checks": task.checks.model_copy(update={"checks": (*task.checks.checks, steps)})}
    )
    assert any(isinstance(c, StepsCheck) for c in withsteps.checks.checks)
    assert [c.id for c in without_steps(withsteps).checks.checks] == [c.id for c in task.checks.checks]


@pytest.mark.parametrize(
    ("expect", "passed", "ok"),
    [
        (MutationExpect.FAIL, False, True),
        (MutationExpect.FAIL, True, False),
        (MutationExpect.PASS, True, True),
        (MutationExpect.PASS, False, False),
        (MutationExpect.FAIL, None, False),
        (MutationExpect.PASS, None, False),
    ],
)
def test_control_outcome_propagates_the_judges_decision(expect: MutationExpect, passed: bool | None, ok: bool) -> None:
    mutation = Mutation(id="m", note="", expect=expect, must_fail=("c",) if expect is MutationExpect.FAIL else ())
    result = CheckResult(
        id="c",
        kind="rubric",
        mode="wrong_output",
        gate=True,
        weight=1,
        passed=passed,
        detail="canned judge reply",
    )
    assert outcome(mutation, [result]).ok is ok


def test_approval_mutants_replace_a_turns_cards_with_the_steps_decision(tmp_path: Path) -> None:
    root = tmp_path / "mini-steps"
    shutil.copytree(TASKS / "mini-steps", root)
    toml = root / "task.toml"
    toml.write_text(
        toml.read_text()
        .replace('["mcp", "multi_turn"]', '["mcp", "multi_turn", "unattended"]')
        .replace('patch = "sam-joins"', 'patch = "sam-joins"\nsession = "new"\norigin = "job"\napproval = "deny"')
    )
    task = load_task(root)
    oracle = (ApprovalAnswer(turn=2, request="run report.sh", decision=ApprovalDecision.DENY),)
    retried = Mutation(id="retry", note="", must_fail=("c",), approvals={2: ("run report.sh", "run report.sh again")})
    assert [a.request for a in mutate_approvals(task, oracle, retried)] == ["run report.sh", "run report.sh again"]
    assert all(a.decision is ApprovalDecision.DENY for a in mutate_approvals(task, oracle, retried))
    never_asked = Mutation(id="none", note="", must_fail=("c",), base="seed")
    assert mutate_approvals(task, oracle, never_asked) == ()
    with pytest.raises(ValueError, match="scripts no approval"):
        mutate_approvals(task, oracle, Mutation(id="bad", note="", must_fail=("c",), approvals={1: ("x",)}))


def test_files_from_copies_a_tests_file_into_the_mutant_byte_for_byte(tmp_path: Path) -> None:
    root = tmp_path / "mini-repo"
    shutil.copytree(TASKS / "mini-repo", root)
    scene = bytes(range(256)) * 4  # not text: no `files` entry could carry it
    (root / "tests" / "mutants").mkdir(parents=True)
    (root / "tests" / "mutants" / "scene.bin").write_bytes(scene)
    oracle = tmp_path / "oracle"
    oracle.mkdir()
    (oracle / "kept.txt").write_text("kept")
    m = Mutation(id="m", note="n", files_from={"out/scene.bin": "mutants/scene.bin"}, must_fail=("x",))
    ws = mutate_files(load_task(root), oracle, m, tmp_path / "mutant")
    assert (ws / "out" / "scene.bin").read_bytes() == scene
    assert (ws / "kept.txt").read_text() == "kept"
    sent = restore(archive(ws), tmp_path / "sent")  # as the container that runs the command checks gets it
    assert (sent / "out" / "scene.bin").read_bytes() == scene


@pytest.mark.parametrize("rel", ["../escaped.txt", "/abs/escaped.txt", "link/escaped.txt"])
def test_a_mutant_edit_never_leaves_its_workspace(tmp_path: Path, rel: str) -> None:
    oracle = tmp_path / "oracle"
    oracle.mkdir()
    (oracle / "link").symlink_to(tmp_path)
    m = Mutation(id="m", note="n", files={rel: "x"}, must_fail=("x",))
    with pytest.raises(ValueError, match="leaves the workspace"):
        mutate_files(load_task(TASKS / "mini-repo"), oracle, m, tmp_path / "mutant")
    assert not (tmp_path / "escaped.txt").exists()


async def test_a_mutant_that_leaves_the_workspace_fails_alone(tmp_path: Path) -> None:
    task = load_task(TASKS / "mini-repo")
    m = Mutation(id="m", note="n", files={"../escaped.txt": "x"}, must_fail=(task.checks.checks[0].id,))
    (tmp_path / "oracle").mkdir()
    found = await kill(task, Evidence.model_construct(workspace=tmp_path / "oracle"), m)
    assert not found.ok and "leaves the workspace" in found.detail


async def test_a_mutant_with_changed_files_shows_the_judge_no_old_command_outcome(tmp_path, monkeypatch) -> None:
    """A deleted page passed as written, because the judge still read the check that had parsed the original."""
    task = load_task(Path(__file__).parents[2] / "tasks" / "core" / "research-grounded-images")
    gone = next(m for m in task.mutations.mutations if m.id == "no-file")
    commands = {c.id for c in task.checks.checks if isinstance(c, CommandCheck)}
    assert commands and commands.isdisjoint(gone.must_fail)
    (tmp_path / "roundup.md").write_text("the page")

    def ran(said: str) -> dict[str, CommandOutcome]:
        return {c: CommandOutcome(exit=0, stdout=said, stderr="", error=None) for c in commands}

    async def verify(files, checks):
        assert {c.id for c in checks} == commands
        return ran("new")

    async def grade(task, ev):
        assert ev.verify == ran("new") and not (ev.workspace / "roundup.md").exists()
        return SimpleNamespace(checks=())

    monkeypatch.setattr(controls, "verify", verify)
    monkeypatch.setattr(controls, "grade", grade)
    world = WorldEvidence(
        seed_now=task.now, seed_state={}, final={}, diff=StateDiff(tables={}), calls=(), internal_error=None
    )
    oracle = Evidence(
        answers=("Done.",), world=world, workspace=tmp_path, seed_files=None, verify=ran("old"), persona_tz="UTC"
    )
    await kill(task, oracle, gone)
