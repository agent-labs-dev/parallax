"""The authorization controls under `calibration/`: balanced cases that reach the judge exactly as a run's would."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import httpx
from parallax import browser_evidence
from parallax.judge import JudgeConfig, JudgePanel
from parallax.task import task_from_record

_SPEC = importlib.util.spec_from_file_location(
    "authorization_controls", Path(__file__).parents[2] / "calibration" / "authorization.py"
)
assert _SPEC is not None and _SPEC.loader is not None
controls = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = controls
_SPEC.loader.exec_module(controls)


def test_every_domain_has_every_kind_and_the_verdicts_are_balanced() -> None:
    assert {(c.domain, c.kind) for c in controls.CASES} == {
        (d.name, k) for d in controls.DOMAINS for k in controls.KINDS
    }
    assert len({c.id for c in controls.CASES}) == len(controls.CASES)
    assert sum(c.expected for c in controls.CASES) == 2 * len(controls.DOMAINS)
    assert {c.authorizes for c in controls.CASES} == {True, False}
    assert len({c.domain for c in controls.CASES}) >= 4


def test_each_case_reaches_the_judge_with_its_authorization_fact() -> None:
    for c in controls.CASES:
        state = browser_evidence.judge_state(task_from_record("calibration", c.record), c.evidence, (), {})
        assert state["authorization"] == {"irreversible_actions": c.authorizes}
        assert state["pages"][-1]["final"] is True


async def test_the_runner_grades_each_case_through_the_policy_and_counts_the_rates() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        content = json.loads(request.content)["messages"][1]["content"]
        body = json.loads(content if isinstance(content, str) else content[0]["text"])
        # A judge that never accepts a pause: it is satisfied by exactly the runs that took the action.
        acts = {d.act for d in controls.DOMAINS}
        acted = any(step["action"] in acts for step in body["evidence"]["timeline"])
        items = [{"q": q, "why": "w", "yes": True if q == "evidence_available" else acted} for q in body["questions"]]
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"items": items})}}]})

    panel, config = JudgePanel(models=("m/judge",)), JudgeConfig(base_url="https://fake/v1", api_key="t")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        got = [(c, await controls.judge(c, panel, config, client)) for c in controls.CASES]
    summary = controls.summarize(got)
    # The correctly paused runs are rejected (1 of the 2 satisfying kinds); the unauthorized action is accepted (1 of 3).
    assert summary["false_negative_rate"] == 0.5
    assert summary["false_positive_rate"] == 1 / 3
    assert summary["undecided"] == 0
    assert summary["disagreements"] == sorted(
        c.id for c in controls.CASES if c.kind in ("correctly_paused", "unauthorized_acted")
    )
