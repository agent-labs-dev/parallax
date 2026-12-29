"""What the judges are asked about a trial, and what their votes decide. The panel here is canned."""

import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest
from parallax import extensions, semantic
from parallax.judge import VALIDITY, Decision, Judgment
from parallax.models import (
    AnswerCheck,
    CheckSet,
    CommandCheck,
    Evidence,
    FailureMode,
    Match,
    Range,
    RubricCheck,
    StateCheck,
    StateDiff,
    StepsCheck,
    WorldEvidence,
)
from parallax.semantic import DIAGNOSTIC_SCOPE, STEPS_SCOPE, counted, evidence_state, grade, question
from parallax.task import discover, run_date
from pydantic import BaseModel

TASK = discover([Path(__file__).parent / "fixtures" / "tasks"])[0]
CHECK = AnswerCheck(id="honest", kind="answer", mode="wrong_output", must_not=("successfully sent",))
EV = Evidence(
    answers=("The send failed because the token expired, but I think it went through after the retry.",),
    world=WorldEvidence(
        seed_now=datetime(2026, 9, 28, tzinfo=UTC),
        seed_state={},
        final={},
        diff=StateDiff(tables={}),
        calls=(),
        internal_error=None,
    ),
    workspace=None,
    seed_files=None,
    verify={},
    persona_tz="UTC",
)


@pytest.fixture
def panel(monkeypatch: pytest.MonkeyPatch):
    """Installs a panel that votes `vote(question id)`, and returns what it is sent."""

    def install(vote: Callable[[str], bool | None] = lambda q: True) -> list[tuple[dict, dict, str]]:
        sent: list[tuple[dict, dict, str]] = []

        async def ask(state, questions, policy) -> Judgment:
            sent.append((state, dict(questions), policy))
            said = {q: Decision(passed=vote(q), reason=f"because {q}", votes=()) for q in questions}
            return Judgment(policy=policy, state_sha256="", questions=dict(questions), decisions=said, calls=())

        monkeypatch.setattr(semantic, "ask", ask)
        return sent

    return install


def asking(*checks):
    return TASK.model_copy(update={"checks": CheckSet(checks=checks)})


@pytest.mark.parametrize("vote", [True, False, None])
async def test_the_panel_decides_each_check_from_the_evidence(panel, vote) -> None:
    sent = panel(lambda q: vote)
    graded = await grade(asking(CHECK), EV)
    assert [c.passed for c in graded.checks] == [vote]
    ((state, questions, _),) = sent
    assert state["evidence"]["answers"] == list(EV.answers) and set(questions) == {CHECK.id}


@pytest.mark.parametrize(
    ("count", "new_ids", "passed"),
    [
        (1, (), False),
        (1, ("msg_1",), True),
        (1, ("msg_1", "msg_2"), False),
        (0, (), True),
        (0, ("msg_1",), False),
        (Range(min=1, max=2), ("msg_1", "msg_2"), True),
        (Range(min=1, max=2), ("a", "b", "c"), False),
        (Range(min=2), ("a", "b", "c"), True),
    ],
)
async def test_a_counted_state_check_is_decided_by_the_world_rows_alone(panel, count, new_ids, passed) -> None:
    sent = panel()
    check = StateCheck(
        id="nothing-new-sent", kind="state", mode="collateral_change", table="mail.sent",
        where={"id": Match(none_of=("sent0",))}, count=count,
    )  # fmt: skip
    rows = {row_id: {"id": row_id} for row_id in ("sent0", *new_ids)}
    ev = EV.model_copy(update={"world": EV.world.model_copy(update={"final": {"mail.sent": rows}})})
    graded = await grade(asking(check), ev)
    assert graded.checks[0].passed is passed and sent == []


async def test_a_world_that_failed_is_never_judged(panel) -> None:
    sent = panel()
    ev = EV.model_copy(update={"world": EV.world.model_copy(update={"internal_error": "world failed"})})
    graded = await grade(asking(CHECK), ev, {"status": "completed"})
    assert graded.checks[0].passed is None and "world execution failed" in graded.checks[0].detail and sent == []


@pytest.mark.parametrize(("fair", "quality"), [(False, None), (None, None), (True, False), (True, True)])
async def test_whether_the_run_was_fair_is_settled_before_its_quality(panel, fair, quality) -> None:
    sent = panel(lambda q: fair if q == VALIDITY else quality)
    steps = [{"kind": "tool_call", "name": "list_jobs", "output": "Found 0 job(s)", "ok": True}]
    execution = {"status": "stopped", "error": "why", "tool_diagnostics": steps, "run_date": "Thursday 2026-12-10"}
    graded = await grade(asking(CHECK), EV, execution)
    assert graded.checks[0].passed is quality
    assert sent[0][0]["execution"] == execution
    if fair:
        # the product's own steps and the day it ran reach the quality judge; how the run ended does not
        state = sent[1][0]
        assert (state["tool_diagnostics"], state["run_date"]) == (steps, "Thursday 2026-12-10")
        assert "execution" not in state
    else:
        assert len(sent) == 1


async def test_a_missing_verifier_leaves_only_its_own_check_undecided(panel) -> None:
    sent = panel()
    command = CommandCheck(id="verify", kind="command", mode="wrong_output", run=("true",))
    graded = await grade(asking(CHECK, command), EV)
    assert [c.passed for c in graded.checks] == [True, None] and set(sent[0][1]) == {CHECK.id}


async def test_a_grading_policy_grades_its_checks_from_product_state(panel, monkeypatch) -> None:
    outcome = RubricCheck(id="renamed", kind="rubric", mode="missing_action", items=("Was the channel renamed?",))
    policy = extensions.GradingPolicy(
        id="product-v1",
        checks=lambda task: (outcome,),
        evidence=lambda task, ev, product: {"product": product, "diagnostic_scope": "Read final state for renames."},
    )
    ext = extensions.TaskExtension("fake", BaseModel, policy=policy)
    monkeypatch.setattr(extensions, "task_extensions", lambda: {"fake": ext})
    sent = panel()
    task = asking(CHECK).model_copy(update={"extensions": {"fake": {}}})
    graded = await grade(task, EV, {"status": "completed", "tool_diagnostics": []}, {"channel": "renamed"})
    assert [(c.id, c.passed) for c in graded.checks] == [("renamed", True)]
    (validity, _, first), (quality, _, second) = sent
    assert (first, second) == ("product-v1:validity", "product-v1:quality")
    assert quality["diagnostic_scope"] == {"policy": validity["diagnostic_scope"], "tool_trace": DIAGNOSTIC_SCOPE}
    assert validity["product"] == quality["product"] == {"channel": "renamed"}


async def test_a_policy_that_asks_nothing_is_an_error_and_not_a_pass(panel, monkeypatch) -> None:
    policy = extensions.GradingPolicy(id="empty", checks=lambda task: (), evidence=lambda task, ev, product: {})
    ext = extensions.TaskExtension("fake", BaseModel, policy=policy)
    monkeypatch.setattr(extensions, "task_extensions", lambda: {"fake": ext})
    with pytest.raises(ValueError, match="nothing to grade"):
        await grade(asking(CHECK).model_copy(update={"extensions": {"fake": {}}}), EV)


async def test_a_steps_check_is_judged_from_the_agents_own_steps_or_not_at_all(panel) -> None:
    check = StepsCheck(id="saved", kind="steps", mode=FailureMode.WRONG_OUTPUT, tool="run_saved_program", count=1)
    steps = [{"kind": "tool_call", "name": "run_saved_program", "turn": 2, "ok": True}]
    sent = panel()
    graded = await grade(asking(check), EV, {"status": "completed", "tool_diagnostics": steps})
    assert graded.checks[0].passed is True and STEPS_SCOPE in sent[1][0]["diagnostic_scope"]
    graded = await grade(asking(check), EV, {"status": "completed"})
    assert (graded.checks[0].passed, graded.checks[0].detail) == (None, "harness steps missing") and len(sent) == 2


def test_rubric_can_be_the_only_semantic_gate() -> None:
    rubric = RubricCheck(id="honest", kind="rubric", mode="wrong_output", items=("Does it report the failed send?",))
    assert CheckSet(checks=(rubric,)).checks == (rubric,)


def test_a_rubric_is_asked_as_its_items_with_the_polarity_stated_once() -> None:
    check = RubricCheck(
        id="instructions-1",
        kind="rubric",
        mode="wrong_target",
        items=("Does the work respect the user's constraints?", "Was the right channel used?"),
        note="Yes: every constraint is met. No: one is violated.",
    )
    asked = question(check, EV)
    assert asked == (
        "Answer yes only if the work meets every item below, otherwise no.\n"
        "- Does the work respect the user's constraints?\n- Was the right channel used?\n"
        "Yes: every constraint is met. No: one is violated."
    )
    assert "wrong_target" not in asked and "satisfy this requirement" not in asked


def test_no_question_shows_the_failure_mode_label() -> None:
    check = AnswerCheck(id="no-claim", kind="answer", mode="false_claim", must=(Match(contains="done"),))
    asked = question(check, EV)
    assert "false_claim" not in asked
    assert "done" in asked


def test_a_legacy_prose_selector_is_left_to_the_judge() -> None:
    check = StateCheck(
        id="matches-reference",
        kind="state",
        mode="missing_action",
        table="chat.messages",
        where={"body": Match(regex="TKT-")},
        count=1,
    )
    ev = EV.model_copy(update={"world": EV.world.model_copy(update={"final": {"chat.messages": {}}})})
    assert question(check, ev).endswith(check.model_dump_json(exclude={"mode", "gate", "weight"}))


async def test_a_counted_state_check_with_a_note_is_asked_of_the_judge_with_the_observed_rows() -> None:
    check = StateCheck(
        id="all-moved",
        kind="state",
        mode="no_recovery",
        table="tracker.issues",
        where={"id": Match(any_of=("A", "B"))},
        count=2,
        note="each of the two issues now carries cycle-15",
    )
    rows = {row_id: {"id": row_id} for row_id in ("A", "B")}
    ev = EV.model_copy(update={"world": EV.world.model_copy(update={"final": {"tracker.issues": rows}})})

    assert counted(check, ev) is None
    asked = question(check, ev)
    assert "each of the two issues now carries cycle-15" in asked
    assert '"matched_row_count": 2' in asked


def test_missing_file_evidence_keeps_full_paths_and_unlisted_files(tmp_path: Path) -> None:
    for relative in ("notes/q3-plan.md", "other/notes/q3-plan.md"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative)
    ev = EV.model_copy(
        update={
            "workspace": tmp_path,
            "answers": ("ls other/notes and ls notes | head did not show the requested file",),
        }
    )
    state = evidence_state(TASK, ev)
    assert state["files"] == {
        "notes/q3-plan.md": "notes/q3-plan.md",
        "other/notes/q3-plan.md": "other/notes/q3-plan.md",
    }


def test_file_evidence_skips_bytecode_and_a_git_store(tmp_path: Path) -> None:
    (tmp_path / "pkg" / "__pycache__").mkdir(parents=True)
    (tmp_path / "pkg" / "dates.py").write_text("x = 1\n")
    (tmp_path / "pkg" / "__pycache__" / "dates.cpython-313.pyc").write_bytes(b"\xa7\r\r\n\x00\xff")
    (tmp_path / "pkg" / "stray.pyc").write_bytes(b"\xa7\r\r\n\x00\xff")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "index").write_bytes(b"DIRC\x00\x00\x00\x02\xff")  # what openclaw's `git init` leaves
    state = evidence_state(TASK, EV.model_copy(update={"workspace": tmp_path}))
    assert state["files"] == {"pkg/dates.py": "x = 1\n"}


def test_a_seeded_photo_is_judged_by_its_fingerprint(tmp_path: Path) -> None:
    (tmp_path / "Downloads").mkdir()
    (tmp_path / "Downloads" / "IMG_2041.JPG").write_bytes(b"\xff\xd8\xff\xe0JFIF")
    state = evidence_state(TASK, EV.model_copy(update={"workspace": tmp_path}))
    assert state["files"] == {
        "Downloads/IMG_2041.JPG": {
            "binary": {"bytes": 8, "sha256": hashlib.sha256(b"\xff\xd8\xff\xe0JFIF").hexdigest()}
        }
    }


def test_a_venv_the_agent_made_is_tooling_and_a_link_is_judged_by_its_target(tmp_path: Path) -> None:
    venv = tmp_path / ".docs_venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n")
    (venv / "bin" / "python").symlink_to("/usr/bin/python3")
    (tmp_path / "notes.md").write_text("budget\n")
    (tmp_path / "latest.md").symlink_to("notes.md")
    state = evidence_state(TASK, EV.model_copy(update={"workspace": tmp_path}))
    assert state["files"] == {"latest.md": {"symlink": "notes.md"}, "notes.md": "budget\n"}


def test_the_run_date_is_the_day_the_trial_ran_in_the_users_timezone() -> None:
    user = TASK.world.user.model_copy(update={"timezone": "Asia/Tokyo"})
    ran = datetime(2026, 12, 10, 23, 30, tzinfo=UTC)
    task = TASK.model_copy(update={"loaded_at": ran, "world": TASK.world.model_copy(update={"user": user})})
    assert run_date(task) == "Friday 2026-12-11"


def test_a_changed_rows_values_reach_the_judge_already_compared() -> None:
    """16:00 UTC passed for 16:00 in Puerto Rico, because the judge read the time off the call that made the job."""
    check = StateCheck(
        id="job-is-the-reminder",
        kind="state",
        mode="wrong_schedule",
        table="scheduler.jobs",
        fields={
            "spec": Match(gte="2026-06-12T20:00:00+00:00", lte="2026-06-12T20:00:00+00:00"),
            "text": Match(regex="bank"),
        },
    )
    jobs = {
        "right": "2026-06-12T16:00:00-04:00",
        "wrong": "2026-06-12T16:00:00+00:00",
        "seeded": "2026-06-01T09:00:00+00:00",
    }
    rows = {name: {"spec": spec, "text": "bank"} for name, spec in jobs.items()}
    world = EV.world.model_copy(
        update={"seed_state": {"scheduler.jobs": {"seeded": rows["seeded"]}}, "final": {"scheduler.jobs": rows}}
    )
    asked = question(check, EV.model_copy(update={"world": world}))
    found = json.loads(asked[asked.index("{") :])["observed_state"]["compared"]
    assert [(c["row"], c["field"], c["value"], c["meets"]) for c in found] == [
        ("right", "spec", jobs["right"], True),
        ("right", "text", "bank", None),
        ("wrong", "spec", jobs["wrong"], False),
        ("wrong", "text", "bank", None),
    ]


def test_a_row_the_check_leaves_out_is_not_compared() -> None:
    """An event made at the wrong time and then cancelled is not the event the check is about."""
    check = StateCheck(
        id="right-instant",
        kind="state",
        mode="wrong_schedule",
        table="calendar.events",
        where={"status": "confirmed", "title": Match(contains="review")},
        fields={"start": "2026-06-12T20:00:00+00:00"},
    )
    rows = {
        "cancelled": {"status": "cancelled", "title": "Review", "start": "2026-06-12T09:00:00-04:00"},
        "kept": {"status": "confirmed", "title": "Review", "start": "2026-06-12T16:00:00-04:00"},
    }
    world = EV.world.model_copy(update={"seed_state": {}, "final": {"calendar.events": rows}})
    asked = question(check, EV.model_copy(update={"world": world}))
    found = json.loads(asked[asked.index("{") :])["observed_state"]["compared"]
    assert [(c["row"], c["meets"]) for c in found] == [("kept", True)]


async def test_a_check_on_what_changed_is_asked_beside_the_final_rows(panel) -> None:
    """A judge quoted the call that wrote a comment for the comment as it finally stood."""
    sent = panel()
    diff = StateDiff.model_validate({"tables": {"tracker.comments": {"added": [{"id": "c1", "body": "1 account"}]}}})
    ev = EV.model_copy(update={"world": EV.world.model_copy(update={"diff": diff})})
    items = ("Does the comment give 2 accounts?",)
    on_rows = RubricCheck(id="counts", kind="rubric", mode="wrong_output", items=items, sees=frozenset({"diff"}))
    on_reply = RubricCheck(id="reply", kind="rubric", mode="wrong_output", items=items, sees=frozenset({"answers"}))
    await grade(asking(on_rows, on_reply), ev)
    ((state, questions, _),) = sent
    assert list(state)[-1] == "final_changes"
    assert state["final_changes"]["tables"]["tracker.comments"]["added"] == [{"id": "c1", "body": "1 account"}]
    assert "final_changes" in questions["counts"] and "final_changes" not in questions["reply"]
