"""The real Hermes CLI in its own image, with the model scripted. Nothing here reaches a network."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml
from inspect_ai import eval as run_eval
from inspect_ai.log import read_eval_log
from inspect_ai.model import ContentReasoning, ContentText, ModelOutput, get_model
from inspect_ai.scorer import Score, accuracy, scorer
from parallax import agents
from parallax.agents.controls import substitute
from parallax.agents.hermes import COMPOSE, hermes
from parallax.scenario import TURNS, evaluation, evidence
from parallax.task import load_task

ROOT = Path(__file__).parents[2]
IMAGE = yaml.safe_load(COMPOSE.read_text())["services"]["default"]["image"]

# reasoning only its provider can read, as OpenRouter returns it
SEALED = ContentReasoning(
    reasoning="c2VhbGVk",
    signature='reasoning-details://[{"type": "reasoning.encrypted", "data": "c2VhbGVk", "format": "x", "index": 0}]',
    redacted=True,
)

pytestmark = pytest.mark.docker


@pytest.fixture(autouse=True)
def _image() -> None:
    if subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode:
        pytest.skip(f"{IMAGE} is not built here: docker compose -f {COMPOSE} build")


def test_openrouter_default_matches_the_offline_hermes_image():
    default = subprocess.check_output(
        [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--entrypoint",
            "/opt/hermes/.venv/bin/python",
            "-w",
            "/opt/hermes",
            IMAGE,
            "-c",
            "from hermes_cli.models import get_default_model_for_provider; print(get_default_model_for_provider('openrouter'))",
        ],
        text=True,
    ).strip()
    assert default and agents.load("hermes").default_model == f"openrouter/{default}"


def scripted(task):
    """A model that follows the task's own solution, one tool call at a time, and keeps every request."""
    steps = list(yaml.safe_load((task.path / "solution" / "oracle.yaml").read_text())["steps"].values())
    saved: dict = {}
    requests: list[list] = []

    def reply(input, tools, tool_choice, config):
        if not tools:  # hermes asks for a session title on the side
            return ModelOutput.from_content("scripted", "A title")
        requests.append(input)
        asked = [i for i, m in enumerate(input) if m.role == "user"]
        done = [m for m in input[asked[-1] + 1 :] if m.role == "tool"]
        # a new session starts over at one user message, so the step is found by what has been asked in all of them
        prompts = list(dict.fromkeys(m.text for r in requests for m in r if m.role == "user"))
        step = steps[prompts.index(input[asked[-1]].text)]
        calls = step["calls"]
        if done and "save" in (last := calls[len(done) - 1]):
            text = done[-1].text
            wrapped, _ = json.JSONDecoder().raw_decode(text, text.index("{"))  # inside hermes's untrusted-content note
            saved[last["save"]] = json.loads(wrapped["result"])
        if len(done) == len(calls):
            # a reasoning model's reply, as OpenRouter's hosts return it: the reasoning can carry tags of its own
            thought = ContentReasoning(reasoning="<think>All done.</think>", signature="reasoning_content")
            return ModelOutput.from_content("scripted", [thought, ContentText(text=step["answer"])])
        call = calls[len(done)]
        args = substitute(json.loads(json.dumps(call.get("args", {}), default=str)), saved)
        assert {"tool_search", "tool_call", "web_search", "browser_exec"} <= {t.name for t in tools}
        name = "tool_call"
        args = {"calls": [{"name": f"mcp__world__{call['tool']}", "arguments": args}]}
        # one id for every call, with characters hermes rewrites: both happen on real hosts
        output = ModelOutput.for_tool_call("scripted", name, args, content="", tool_call_id="functions.call:0")
        output.message.content = [SEALED, ContentText(text="On it.")]
        return output

    return get_model("mockllm/scripted", custom_outputs=reply, memoize=False), requests


@scorer(metrics=[accuracy()])
def unjudged():
    async def score(state, target) -> Score:
        return Score.unscored(
            reason="not_judged", metadata={"calls": [(c.turn, c.tool, c.ok) for c in evidence(state).calls]}
        )

    return score


@pytest.mark.parametrize(
    ("path", "calls", "carried"),
    [
        (
            "tests/core/fixtures/tasks/mini-steps",
            [(1, "mail_create_draft"), (2, "mail_update_draft"), (2, "mail_send_draft")],
            True,
        ),
        ("tasks/core/schedule-event-driven-watch", [(1, "scheduler_create_job"), (2, "mail_search")], False),
    ],
    ids=["a-second-turn-resumes-the-session", "a-scheduled-event-starts-a-new-one"],
)
def test_hermes_works_in_the_seeded_world_over_the_bridge(tmp_path, path, calls, carried):
    task = load_task(ROOT / path)
    model, requests = scripted(task)
    log = run_eval(
        evaluation([task], hermes, unjudged(), sandbox=("docker", str(COMPOSE))),
        model=model, log_dir=str(tmp_path), display="none",
    )[0]  # fmt: skip
    (sample,) = read_eval_log(log.location).samples
    assert sample.error is None, sample.error
    assert sample.scores["unjudged"].metadata["calls"] == [[*c, True] for c in calls]
    turns = sample.store[TURNS]
    # Each turn's record holds its own steps alone, though a resumed session sends the earlier ones again.
    reported = [(n, s) for n, t in enumerate(turns, 1) for s in t["steps"] if s["kind"] == "tool_call"]
    assert all(step["name"] == "tool_call" for _, step in reported)
    assert [(n, call["name"]) for n, step in reported for call in step["args"]["calls"]] == [
        (n, f"mcp__world__{name}") for n, name in calls
    ]
    answers = [
        s["answer"].strip()
        for s in yaml.safe_load((task.path / "solution" / "oracle.yaml").read_text())["steps"].values()
    ]
    assert [t["answer"] for t in turns] == answers
    assert (sum(m.role == "user" for m in requests[-1]) == 2) is carried
    # The model gets its own reasoning back behind each call it made, a resumed session's earlier turns included.
    acted = [m for m in requests[-1] if m.role == "assistant" and m.tool_calls]
    assert acted and all([c for c in m.content if c.type == "reasoning"] == [SEALED] for m in acted)


def test_a_file_diff_is_not_part_of_the_final_reply(tmp_path):
    task = load_task(ROOT / "tests/core/fixtures/tasks/mini-mail")
    answer = "I saved the note."
    calls = []

    def reply(input, tools, tool_choice, config):
        if not tools:
            return ModelOutput.from_content("scripted", "A title")
        calls.append(input)
        if len(calls) == 1:
            return ModelOutput.for_tool_call(
                "scripted", "write_file", {"path": "note.txt", "content": "Meeting at noon."}, content=""
            )
        return ModelOutput.from_content("scripted", answer)

    log = run_eval(
        evaluation([task], hermes, unjudged(), sandbox=("docker", str(COMPOSE))),
        model=get_model("mockllm/scripted", custom_outputs=reply, memoize=False),
        log_dir=str(tmp_path),
        display="none",
    )[0]
    (sample,) = read_eval_log(log.location).samples
    assert sample.error is None, sample.error
    (turn,) = sample.store[TURNS]
    assert [step["name"] for step in turn["steps"] if step["kind"] == "tool_call"] == ["write_file"]
    assert turn["answer"] == answer
