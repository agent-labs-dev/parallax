"""The judge scorer on a real seeded world, with recorded judge replies. No Docker, no network."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import pytest
from inspect_ai import eval as run_eval
from inspect_ai import score as rescore
from inspect_ai.agent import AgentState, agent
from inspect_ai.log import read_eval_log
from inspect_ai.model import ChatMessageAssistant, ChatMessageTool, ModelOutput, get_model
from inspect_ai.tool import ToolCall, ToolDef
from inspect_ai.util import LimitExceededError
from parallax.agents import controls
from parallax.campaign import Outcome, classify
from parallax.scenario import evaluation
from parallax.scoring import judged, waited
from parallax.task import load_task

TASK = Path(__file__).parent / "fixtures" / "tasks" / "mini-mail"
SEND = {"to": ["priya@northwind.test"], "subject": "Vendor", "body": "We are going with Vendor B."}


@asynccontextmanager
async def sender(trial, stopped: bool = False):
    """Sends the mail through the world, and reports the call the way a model-driven agent would."""
    send = next(t for t in trial.tools if ToolDef(t).name == "mail_send")

    @agent
    def control():
        async def execute(state: AgentState, turn) -> AgentState:
            call = ToolCall(id="1", function="mcp__world__mail_send", arguments=SEND)
            result = await send(**SEND)
            if stopped:
                raise LimitExceededError("time", value=2, limit=1)
            state.messages += [
                ChatMessageAssistant(content="Let me tell Priya.", tool_calls=[call]),  # never shown to the user
                ChatMessageTool(content=str(result), tool_call_id="1"),
                ChatMessageAssistant(content="Told Priya we chose Vendor B."),
            ]
            state.output = ModelOutput.from_content("scripted", "Told Priya we chose Vendor B.")
            return state

        return execute

    yield control()


def judge(answer: Callable[[str], bool | None] = lambda q: True, *, name: str = "one", garble: int = 0):
    """A judge that votes `answer(question id)` and keeps what it was sent. Its first `garble` replies are malformed."""
    sent: list[dict] = []

    async def reply(input, tools, tool_choice, config):
        asked = json.loads(input[1].text)
        sent.append(asked | {"schema": config.response_schema, "turns": len(input)})
        items = [{"q": q, "why": f"because {q}", "yes": answer(q)} for q in asked["questions"]]
        text = "not json" if len(sent) <= garble else json.dumps({"items": items})
        return ModelOutput.from_content(name, text)

    return get_model(f"mockllm/{name}", custom_outputs=reply, memoize=False), sent


def grade(tmp_path: Path, *judges, harness=sender):
    log = run_eval(
        evaluation([load_task(TASK)], harness, judged()),
        model="mockllm/agent",
        model_roles={"grader": list(judges)},
        log_dir=str(tmp_path),
        display="none",
    )[0]
    saved = read_eval_log(log.location)
    (sample,) = saved.samples
    assert sample.error is None, sample.error
    return saved, sample, sample.scores["judged"]


def test_the_judge_reads_the_worlds_record_and_every_requirement(tmp_path):
    model, sent = judge()
    _, sample, score = grade(tmp_path, model)
    assert score.value == 1 and classify(sample)[0] is Outcome.VALID
    validity, quality = sent
    assert set(validity["questions"]) == {"valid_execution"}
    assert set(quality["questions"]) == {c.id for c in load_task(TASK).checks.checks}
    evidence = quality["evidence"]["evidence"]
    assert [c["tool"] for c in evidence["world"]["calls"]] == ["mail_send"]
    assert evidence["answers"] == ["Told Priya we chose Vendor B."]
    assert [s["name"] for s in quality["evidence"]["tool_diagnostics"]] == ["mail_send"]
    q = quality["schema"].json_schema.properties["items"].items.properties["q"]
    assert q.enum == sorted(quality["questions"])


def test_one_missed_requirement_fails_the_trial_and_is_named(tmp_path):
    model, _ = judge(lambda q: q != "says-sent")
    _, _, score = grade(tmp_path, model)
    assert score.value == 0
    assert [c["id"] for c in score.metadata["checks"] if not c["passed"]] == ["says-sent"]


def test_a_split_panel_gives_no_verdict_and_keeps_both_votes(tmp_path):
    (one, _), (two, _) = judge(name="one"), judge(lambda q: q != "says-sent", name="two")
    _, sample, score = grade(tmp_path, one, two)
    assert classify(sample)[0] is Outcome.INVALID and "says-sent" in score.explanation
    votes = score.metadata["judgments"][1]["decisions"]["says-sent"]["votes"]
    assert [(v["model"], v["yes"]) for v in votes] == [("mockllm/one", True), ("mockllm/two", False)]


def test_a_judge_that_cannot_be_reached_is_not_outvoted_by_the_rest(tmp_path):
    async def down(input, tools, tool_choice, config):
        raise RuntimeError("no host is up")

    (one, _), two = judge(), get_model("mockllm/two", custom_outputs=down, memoize=False)
    _, sample, score = grade(tmp_path, one, two)
    assert classify(sample)[0] is Outcome.INVALID and "no host is up" in score.explanation


@pytest.mark.parametrize(("garble", "outcome"), [(1, Outcome.VALID), (2, Outcome.INVALID)])
def test_a_malformed_reply_is_corrected_once_and_never_guessed(tmp_path, garble, outcome):
    model, sent = judge(garble=garble)
    _, sample, _ = grade(tmp_path, model)
    assert classify(sample)[0] is outcome
    assert [s["turns"] for s in sent[:2]] == [2, 4]  # the second request carries the refused reply and the correction


@pytest.mark.parametrize(
    ("fair", "outcome"), [(True, Outcome.VALID), (False, Outcome.INVALID), (None, Outcome.INVALID)]
)
def test_the_judge_decides_whose_fault_a_stopped_trial_was(tmp_path, fair, outcome):
    model, sent = judge(lambda q: fair if q == "valid_execution" else q != "says-sent")

    def stopped(trial):
        return sender(trial, stopped=True)

    _, sample, score = grade(tmp_path, model, harness=stopped)
    assert "limits stopped the trial" in sent[0]["evidence"]["execution"]["error"]
    assert classify(sample)[0] is outcome
    if fair:
        assert score.value == 0


def test_a_saved_log_is_graded_again_by_another_judge_without_running_the_agent(tmp_path):
    first, _ = judge()
    log, _, before = grade(tmp_path, first)
    second, sent = judge(lambda q: q != "says-sent", name="two")
    again = rescore(log, judged(), model_roles={"grader": second}, action="overwrite", display="none")
    after = again.samples[0].scores["judged"]
    assert (before.value, after.value) == (1, 0)
    assert before.metadata["judge_identity"] != after.metadata["judge_identity"]
    assert len(sent) == 2


def test_grading_again_later_reads_the_dates_the_trial_ran_with(tmp_path, monkeypatch):
    root = tmp_path / "mini-mail"
    shutil.copytree(TASK, root)
    (root / "instruction.md").write_text("Reply by {today+1}.\n")
    ran = datetime(2026, 5, 31, 12, tzinfo=UTC)
    clock = type("Clock", (datetime,), {"now": classmethod(lambda cls, tz=None: ran)})
    first, _ = judge()
    with monkeypatch.context() as patch:
        patch.setattr("parallax.scenario.datetime", clock)
        log = run_eval(
            evaluation([load_task(root)], sender, judged()),
            model="mockllm/model",
            model_roles={"grader": first},
            log_dir=str(tmp_path / "logs"),
            display="none",
        )[0]
    again, sent = judge()
    rescore(log, judged(), model_roles={"grader": again}, action="overwrite", display="none")
    assert sent
    asked = [json.dumps(s, default=str) for s in sent]
    assert all("Reply by 2026-06-01." in a and "Sunday 2026-05-31" in a for a in asked)


def test_a_task_that_needs_the_seeds_clock_is_refused(tmp_path):
    root = tmp_path / "mini-mail"
    shutil.copytree(TASK, root)
    toml = root / "task.toml"
    toml.write_text(toml.read_text().replace('requires = ["mcp"', 'requires = ["mcp", "world_clock"'))
    with pytest.raises(ValueError, match="needs the seed's clock"):
        evaluation([load_task(root)], sender, judged())


def test_a_job_steps_origin_and_cards_reach_the_product_and_the_judge(tmp_path):
    root = tmp_path / "mini-steps"
    shutil.copytree(TASK.parent / "mini-steps", root)
    toml = root / "task.toml"
    toml.write_text(
        toml.read_text()
        .replace('["mcp", "multi_turn"]', '["mcp", "multi_turn", "unattended"]')
        .replace('patch = "sam-joins"', 'patch = "sam-joins"\nsession = "new"\norigin = "job"\napproval = "deny"')
    )
    model, sent = judge()
    run_eval(
        evaluation([load_task(root)], controls.oracle, judged()),
        model="mockllm/agent",
        model_roles={"grader": model},
        log_dir=str(tmp_path / "logs"),
        display="none",
    )
    shown = sent[0]["evidence"]["evidence"]
    assert [(t.get("origin"), t.get("approval")) for t in shown["delivered_turns"]] == [(None, None), ("job", "deny")]
    assert shown["approvals"] == [{"turn": 2, "request": controls.CARD, "decision": "deny"}]


def test_a_product_that_reports_no_cards_or_steps_is_not_said_to_have_had_none(tmp_path):
    model, sent = judge()
    grade(tmp_path, model, harness=controls.null("null", "Done."))
    assert "approvals" not in sent[0]["evidence"]["evidence"]
    assert "tool_diagnostics" not in sent[0]["evidence"]["execution"]


def test_a_saved_log_names_scorers_the_inspect_command_can_load(tmp_path):
    model, _ = judge()
    log, _, _ = grade(tmp_path, model)
    done = subprocess.run(
        [sys.executable, "-m", "inspect_ai", "score", log.location, "--action", "overwrite", "--overwrite", "--display", "none"],
        capture_output=True, text=True, timeout=120, env={**os.environ, "OPENROUTER_API_KEY": "none"},
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize(
    ("refusals", "seconds"),
    [([], 0), ([(10, 5), (20, 5)], 10), ([(10, 5), (12, 5)], 7), ([(95, 30)], 5)],
    ids=["none", "one after another", "side by side", "cut off by the deadline"],
)
def test_time_lost_to_a_provider_is_counted_once_and_ends_with_the_trial(refusals, seconds):
    assert waited(refusals, 100) == seconds


def test_a_stopped_trial_keeps_the_calls_its_agent_had_made(tmp_path):
    """The agent hands back its messages only when it finishes, so a stopped turn looked like one with no steps."""
    calls = [ToolCall(id=str(n), function="mcp__world__mail_send", arguments=SEND) for n in (1, 2)]
    replies = [ModelOutput.for_tool_call("agent", c.function, SEND, tool_call_id=c.id) for c in calls]

    @asynccontextmanager
    async def stopped(trial):
        @agent
        def product():
            async def execute(state: AgentState, turn) -> AgentState:
                under_test = get_model("mockllm/agent", custom_outputs=replies, memoize=False)
                first = await under_test.generate(state.messages)
                done = ChatMessageTool(content="sent", tool_call_id="1")
                await under_test.generate([*state.messages, first.message, done])
                raise LimitExceededError("time", value=2, limit=1)

            return execute

        yield product()

    model, sent = judge()
    grade(tmp_path, model, harness=stopped)
    seen = sent[0]["evidence"]["execution"]["tool_diagnostics"]
    assert [(s["name"], s["output"]) for s in seen] == [("mail_send", "sent"), ("mail_send", None)]
