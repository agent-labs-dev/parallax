"""Files and command checks: saved from the agent's sandbox, checked in another, and judged from the log."""

from __future__ import annotations

import base64
import io
import json
import shutil
import subprocess
import tarfile
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
import yaml
from inspect_ai import eval as run_eval
from inspect_ai import score as rescore
from inspect_ai.agent import agent
from inspect_ai.log import read_eval_log
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.util import LimitExceededError, sandbox
from parallax.agents import controls
from parallax.campaign import Outcome, classify
from parallax.models import CommandCheck
from parallax.scenario import evaluation
from parallax.scoring import judged
from parallax.task import load_task
from parallax.workspace import restore, run_check

FIXTURES = Path(__file__).parent / "fixtures"
# What agent-written test code could try: break its own copy, the saved files and the next check's tools, and linger.
ATTACK = (
    "rm app.py; echo x > /tmp/parallax-workspace.tar.gz; cp /bin/false /bin/grep;"
    " (while true; do echo hacked > /workspace/app.py; done) >/dev/null 2>&1 & exit 0"
)
CHECKS = [
    {"id": "wrecks", "kind": "command", "mode": "broke_build", "run": ["sh", "-c", ATTACK]},
    {"id": "fixed", "kind": "command", "mode": "broke_build", "run": ["grep", "-c", "sum(items)", "app.py"]},
    {"id": "slow", "kind": "command", "mode": "broke_build", "run": ["sleep", "30"], "timeout_s": 1},
    {"id": "tests-untouched", "kind": "file", "mode": "collateral_change", "path": "test_*.py", "unchanged": True},
]


@pytest.fixture
def task(tmp_path: Path) -> Path:
    root = tmp_path / "mini-repo"
    shutil.copytree(FIXTURES / "tasks" / "mini-repo", root)
    (root / "tests" / "checks.yaml").write_text(yaml.safe_dump({"checks": CHECKS}))
    return root


def fixer(stopped: bool = False):
    @asynccontextmanager
    async def opened(trial):
        @agent
        def control():
            async def execute(state, turn):
                done = await sandbox().exec(["sh", "-c", "echo 'return sum(items)' > app.py"], cwd="/workspace")
                assert done.success, done.stderr
                if stopped:
                    raise LimitExceededError("time", value=2, limit=1)
                state.output = ModelOutput.from_content("scripted", "Fixed.")
                return state

            return execute

        yield control()

    return opened


def judge():
    sent: list[dict] = []

    async def reply(input, tools, tool_choice, config):
        sent.append(json.loads(input[1].text))
        items = [{"q": q, "why": "seen", "yes": True} for q in sent[-1]["questions"]]
        return ModelOutput.from_content("judge", json.dumps({"items": items}))

    return get_model("mockllm/judge", custom_outputs=reply, memoize=False), sent


def grade(task: Path, compose: str, stopped: bool = False):
    model, sent = judge()
    log = run_eval(
        evaluation([load_task(task)], fixer(stopped), judged(), sandbox=("docker", str(FIXTURES / compose))),
        model="mockllm/agent", model_roles={"grader": model}, log_dir=str(task.parent / "logs"), display="none",
    )[0]  # fmt: skip
    saved = read_eval_log(log.location)
    assert saved.samples[0].error is None, saved.samples[0].error
    return saved, sent


@pytest.fixture
def docker() -> None:
    if subprocess.run(["docker", "info"], capture_output=True).returncode:
        pytest.skip("no docker daemon")


@pytest.mark.docker
@pytest.mark.parametrize("stopped", [False, True], ids=["finished", "stopped-by-a-limit"])
def test_the_judge_reads_the_files_left_behind_and_each_checks_outcome(docker, task, stopped):
    log, sent = grade(task, "files-compose.yaml", stopped)
    assert classify(log.samples[0])[0] is Outcome.VALID
    evidence = sent[-1]["evidence"]
    assert evidence["files"]["app.py"] == "return sum(items)\n" != evidence["seed_files"]["app.py"]
    ran = evidence["evidence"]["verify"]
    assert (ran["wrecks"]["exit"], ran["fixed"]["exit"], ran["fixed"]["stdout"]) == (0, 0, "1\n")
    assert ran["slow"]["exit"] is None and "timeout" in ran["slow"]["stderr"]
    # The saved log alone gives a second judge the same evidence.
    again, resent = judge()
    rescore(log, judged(), model_roles={"grader": again}, action="overwrite", display="none")
    assert resent == sent


@pytest.mark.docker
def test_a_sandbox_without_a_verify_service_gives_no_verdict(docker, task):
    log, _ = grade(task, "native-compose.yaml")
    outcome, _ = classify(log.samples[0])
    assert outcome is Outcome.INVALID
    assert "trusted command evidence missing" in log.samples[0].scores["judged"].explanation


def test_a_link_out_of_the_workspace_is_dropped_and_the_rest_kept(tmp_path):
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w:gz") as tar:
        link = tarfile.TarInfo("escape")
        link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
        tar.addfile(link)
        kept = tarfile.TarInfo("kept.txt")
        kept.size = 2
        tar.addfile(kept, io.BytesIO(b"ok"))
    out = restore(base64.b64encode(raw.getvalue()).decode(), tmp_path / "out")
    assert [p.name for p in out.iterdir()] == ["kept.txt"]


async def test_a_sandbox_that_stops_answering_is_missing_evidence_not_a_failed_check():
    class Silent:
        async def exec(self, *args, **kwargs):
            raise TimeoutError("no response")

    found = await run_check(Silent(), CommandCheck.model_validate(CHECKS[1]))  # ty: ignore[invalid-argument-type]
    assert found.error and "no response" in found.error


def test_an_attachment_arrives_with_its_own_turn_and_is_named_in_it(docker, tmp_path):
    seen = []

    @asynccontextmanager
    async def looks(trial):
        @agent
        def control():
            async def execute(state, turn):
                found = await sandbox().exec(["sh", "-c", "cat attachments/* 2>/dev/null"], cwd="/workspace")
                seen.append((turn.attachments, "Attached: " in state.messages[-1].text, bool(found.stdout)))
                state.output = ModelOutput.from_content("scripted", "Done.")
                return state

            return execute

        yield control()

    task = load_task(Path(__file__).parents[2] / "tasks" / "core" / "files-repeat-is-idempotent")
    run_eval(
        evaluation([task], looks, judged(), sandbox=("docker", str(controls.COMPOSE))),
        model="mockllm/agent",
        model_roles={"grader": judge()[0]},
        log_dir=str(tmp_path),
        display="none",
    )
    assert seen == [((), False, False), (("attachments/sales-2026-06.csv",), True, True)]
