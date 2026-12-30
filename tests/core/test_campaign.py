"""The campaign layer against mock models priced at a dollar a token. No Docker, no network."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from collections import Counter
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import anyio
import pytest
from inspect_ai.agent import AgentState, agent
from inspect_ai.hooks import BeforeModelGenerate
from inspect_ai.model import (
    ChatMessageUser,
    ContentImage,
    GenerateConfig,
    ModelCost,
    ModelInfo,
    ModelOutput,
    ModelUsage,
    get_model,
    set_model_info,
)
from inspect_ai.scorer import Score, accuracy, scorer
from inspect_ai.util import LimitExceededError
from parallax import campaign
from parallax.campaign import Outcome, remote_spend
from parallax.scenario import COMPLETE, NOW, evaluation
from parallax.scoring import judged as judge_panel
from parallax.task import load_task

TASK = Path(__file__).parents[2] / "tests/core/fixtures/tasks/mini-mail"


def mock(name: str, bill: Counter[str], *, priced: bool = True):
    if priced:
        cost = ModelCost(input=0, output=1_000_000, input_cache_write=0, input_cache_read=0)
        set_model_info(f"mockllm/{name}", ModelInfo(cost=cost))

    async def reply(input, tools, tool_choice, config):
        bill[name] += 1
        await anyio.sleep(0.01)
        output = ModelOutput.from_content(name, "ok")
        output.usage = ModelUsage(input_tokens=1, output_tokens=1, total_tokens=2)
        return output

    return get_model(f"mockllm/{name}", custom_outputs=reply, memoize=False, config=GenerateConfig(max_tokens=1))


def harness(calls: int = 1, *, act=None):
    @asynccontextmanager
    async def opened(trial):
        @agent
        def control():
            async def execute(state: AgentState, turn) -> AgentState:
                async with anyio.create_task_group() as group:
                    for _ in range(calls):
                        group.start_soon(get_model().generate, "x")
                if act:
                    act()
                return state

            return execute

        try:
            yield control()
        finally:
            print("harness closed", flush=True)

    return opened


@scorer(metrics=[accuracy()])
def judged(reason: str = ""):
    async def score(state, target) -> Score:
        if not state.store.get(COMPLETE):
            return Score.unscored(reason="trial_incomplete")
        await get_model(role="grader").generate("grade")
        return Score.unscored(reason=reason) if reason else Score(value=1)

    return score


def go(
    log_dir: Path, bill: Counter[str], *, repeats=1, cap=100.0, reserve=3.0, retries=0, priced=True, reason="", **kw
):
    return campaign.run(
        [evaluation([load_task(TASK)], harness(**kw), judged(reason), repeats=repeats)],
        log_dir,
        model=mock("agent", bill),
        judge=mock("judge" if priced else "unpriced", bill, priced=priced),
        budget_usd=cap,
        reserve_usd=reserve,
        judge_usd=1,
        retries=retries,
    )


def outcomes(trials) -> Counter[Outcome]:
    return Counter(t.outcome for t in trials)


def test_concurrent_trials_and_their_judges_stay_under_the_cap(tmp_path):
    bill: Counter[str] = Counter()
    trials = go(tmp_path, bill, repeats=8, cap=10)
    assert bill.total() <= 10
    found = outcomes(trials)
    assert found[Outcome.VALID] == bill["judge"] >= 3
    assert found.total() == 8 and found[Outcome.VALID] + found[Outcome.INVALID] == 8
    assert all("does not fit" in t.detail for t in trials if t.outcome is Outcome.INVALID)


def test_an_agent_cannot_spend_its_judges_share_and_a_stopped_trial_is_not_a_result(tmp_path):
    bill: Counter[str] = Counter()
    (trial,) = go(tmp_path, bill, calls=10)
    assert bill["agent"] <= 2
    assert trial.outcome is Outcome.INVALID


def test_an_unpriced_judge_is_never_called(tmp_path):
    bill: Counter[str] = Counter()
    (trial,) = go(tmp_path, bill, priced=False)
    assert bill == {"agent": 1}
    assert trial.outcome is Outcome.INVALID and "no known price" in trial.detail


def test_a_retry_keeps_the_failed_attempt_and_a_resume_pays_for_nothing_twice(tmp_path):
    bill: Counter[str] = Counter()
    failures = iter([True])

    def fail_once():
        if next(failures, False):
            raise RuntimeError("injected")

    (trial,) = go(tmp_path, bill, retries=1, act=fail_once)
    assert trial.outcome is Outcome.VALID
    assert [bool(a.error) for a in trial.attempts] == [True, False]
    assert bill == {"agent": 2, "judge": 1}
    (again,) = go(tmp_path, bill, retries=1, act=fail_once)
    assert bill == {"agent": 2, "judge": 1}
    assert [a.uuid for a in again.attempts] == [a.uuid for a in trial.attempts]


@pytest.mark.parametrize(("receipt", "charge"), [([0.1, 0.15], 2.25), ([0], 2), ([], 3)])
def test_a_product_is_charged_what_it_reports(tmp_path, receipt, charge):
    def bills_itself():
        with remote_spend() as reported:
            reported.extend(receipt)

    (trial,) = go(tmp_path, Counter(), act=bills_itself)
    assert trial.outcome is Outcome.VALID
    event = json.loads((tmp_path / "budget.jsonl").read_text().splitlines()[-1])
    assert event["charge_usd"] == charge and event["known"] == bool(receipt)


@pytest.mark.parametrize("held", [1, None], ids=["a stated maximum", "all the agent has left"])
def test_a_product_that_dies_without_a_bill_is_charged_its_maximum(tmp_path, held):
    def bills_itself():
        with remote_spend(held):
            raise RuntimeError("the product died")

    bill: Counter[str] = Counter()
    go(tmp_path, bill, act=bills_itself)
    rows = (tmp_path / "budget.jsonl").read_text().splitlines()
    assert bill == {"agent": 1} and '"charge_usd":2.0' in rows[-1]


def test_a_changed_task_never_inherits_its_old_verdict(tmp_path, monkeypatch):
    bill: Counter[str] = Counter()
    go(tmp_path, bill)
    changed = load_task(TASK).model_copy(update={"hash": "b" * 64})
    monkeypatch.setitem(globals(), "load_task", lambda _: changed)
    with pytest.raises(ValueError, match="or their versions"):
        go(tmp_path, bill)
    assert bill == {"agent": 1, "judge": 1}


def test_a_product_cut_off_mid_call_keeps_its_whole_hold(tmp_path):
    def dies_after_one_bill():
        with remote_spend(1) as reported:
            reported.append(0.25)
            raise TimeoutError

    go(tmp_path, Counter(), act=dies_after_one_bill)
    assert '"charge_usd":2.0' in (tmp_path / "budget.jsonl").read_text().splitlines()[-1]


@pytest.mark.parametrize("maximum", [-0.25, float("nan"), float("inf"), True, 10**400])
def test_an_invalid_remote_maximum_never_starts_the_product(tmp_path, maximum):
    calls = Counter()

    def product():
        with remote_spend(maximum):
            calls["product"] += 1

    (trial,) = go(tmp_path, calls, act=product)
    assert trial.outcome is Outcome.INVALID and "finite" in trial.detail
    assert calls == {"agent": 1}


@pytest.mark.parametrize(
    ("receipt", "charge", "known"),
    [
        ([0.75, -0.5], 2, False),
        ([True], 2, False),
        ([float("nan")], 2, False),
        ([1.25, float("inf")], 2.25, False),
        ([0.75, 0.5], 2.25, True),
    ],
)
def test_a_bad_remote_bill_keeps_the_hold_or_higher_spend_without_a_verdict(tmp_path, receipt, charge, known):
    def product():
        with remote_spend(1) as reported:
            reported.extend(receipt)

    calls = Counter()
    (trial,) = go(tmp_path, calls, act=product, retries=1)
    assert trial.outcome is Outcome.INVALID and "remote" in trial.detail
    assert calls == {"agent": 1}
    event = json.loads((tmp_path / "budget.jsonl").read_text().splitlines()[-1])
    assert event["event"] == "settle" and event["charge_usd"] == charge and event["known"] is known


def test_an_overflowing_bill_cannot_fund_another_attempt(tmp_path):
    calls = Counter()

    def product():
        with remote_spend() as reported:
            reported.extend([1e308, 1e308])

    trials = go(tmp_path, calls, act=product, repeats=2, cap=5)
    assert outcomes(trials) == {Outcome.INVALID: 2}
    assert calls == {"agent": 1}
    settled = json.loads((tmp_path / "budget.jsonl").read_text().splitlines()[-1])
    assert settled["charge_usd"] >= 1e308 and not settled["known"]


def test_overlapping_bills_above_float_range_are_an_estimate(tmp_path):
    def product():
        with remote_spend(0.5) as first:
            first.append(1e308)
            with pytest.raises(LimitExceededError), remote_spend(0.5) as second:
                second.append(1e308)

    (trial,) = go(tmp_path, Counter(), act=product)
    assert trial.outcome is Outcome.INVALID
    settled = json.loads((tmp_path / "budget.jsonl").read_text().splitlines()[-1])
    assert settled["charge_usd"] >= 1e308 and not settled["known"]


def test_unpriced_usage_keeps_only_that_calls_worst_case(tmp_path, monkeypatch):
    compute = campaign.charged

    def invalid_price(data):
        data.usage.total_cost = -1
        return compute(data)

    monkeypatch.setattr(campaign, "charged", invalid_price)
    (trial,) = go(tmp_path, Counter())
    assert trial.outcome is Outcome.VALID
    settled = json.loads((tmp_path / "budget.jsonl").read_text().splitlines()[-1])
    assert settled["charge_usd"] == 2 and not settled["known"]


def test_free_call_after_the_last_cent_does_not_open_a_negative_hold(tmp_path):
    def product():
        for charge in (0.1, 0.1, 0):
            with remote_spend() as reported:
                reported.append(charge)

    (trial,) = go(tmp_path, Counter(), calls=0, act=product, reserve=1.2)
    assert trial.outcome is Outcome.VALID


def test_a_bad_remote_bill_settles_before_the_next_trial_starts(tmp_path):
    receipts = iter([[-1], [0.25]])

    def product():
        with remote_spend() as reported:
            reported.extend(next(receipts))

    trials = go(tmp_path, Counter(), act=product, repeats=2, cap=5)
    assert outcomes(trials) == {Outcome.INVALID: 1, Outcome.VALID: 1}
    events = [json.loads(row) for row in (tmp_path / "budget.jsonl").read_text().splitlines()]
    assert [e["charge_usd"] for e in events if e["event"] == "settle"] == [2, 2.25]


def test_a_remote_error_with_an_invalid_receipt_keeps_the_first_error(tmp_path):
    def product():
        with remote_spend(1) as reported:
            reported.extend([1.25, float("nan")])
            raise RuntimeError("connection lost")

    (trial,) = go(tmp_path, Counter(), act=product)
    assert trial.outcome is Outcome.INVALID and "connection lost" in trial.detail
    assert '"charge_usd":2.25' in (tmp_path / "budget.jsonl").read_text().splitlines()[-1]


def test_logs_without_their_journal_are_not_resumed(tmp_path):
    bill: Counter[str] = Counter()
    go(tmp_path, bill)
    (tmp_path / "budget.jsonl").unlink()
    with pytest.raises(ValueError, match=r"budget\.jsonl"):
        go(tmp_path, bill, repeats=2)
    assert bill == {"agent": 1, "judge": 1}


@pytest.mark.parametrize(
    ("status", "charged"), [(429, 2.0), (503, 2.0), (504, 3.0)], ids=["refused", "no host", "maybe billed"]
)
def test_a_retried_call_is_charged_again_only_if_it_may_have_been_billed(tmp_path, monkeypatch, status, charged):
    class Refused(Exception):
        status_code = status

    failures = iter([True])
    api = type(get_model("mockllm/agent").api)
    generate = api.generate

    async def flaky(self, *args, **kwargs):
        if "agent" in self.model_name and next(failures, False):
            raise Refused
        return await generate(self, *args, **kwargs)

    monkeypatch.setattr(api, "generate", flaky)
    monkeypatch.setattr(api, "should_retry", lambda self, ex: isinstance(ex, Refused))
    (trial,) = go(tmp_path, Counter())
    assert trial.outcome is Outcome.VALID
    assert f'"charge_usd":{charged}' in (tmp_path / "budget.jsonl").read_text().splitlines()[-1]


@pytest.mark.parametrize(
    ("report", "booked"),
    [
        ({"cost": 0.25, "is_byok": False}, 3.25),
        ({"cost": 0.25, "is_byok": True}, 13.0),
        ({"cost": -0.05, "is_byok": False}, 13.0),
        ({}, 13.0),
    ],
    ids=["reported", "own-key-at-the-host", "negative", "unreported"],
)
def test_a_call_is_booked_at_what_openrouter_charged_for_it(tmp_path, monkeypatch, report, booked):
    api = type(get_model("mockllm/agent").api)
    generate = api.generate

    async def reported(self, *args, **kwargs):
        output, call = await generate(self, *args, **kwargs)
        call.response = {"usage": report}
        return output, call

    monkeypatch.setattr(api, "generate", reported)
    go(tmp_path, Counter(), calls=12, reserve=20)
    assert f'"charge_usd":{booked}' in (tmp_path / "budget.jsonl").read_text().splitlines()[-1]


def test_a_trial_without_a_verdict_is_never_a_zero(tmp_path):
    (trial,) = go(tmp_path, Counter(), reason="judge_abstained")
    assert (trial.outcome, trial.detail) == (Outcome.INVALID, "judge_abstained")


def test_sigterm_closes_the_trial_and_leaves_a_resumable_log(tmp_path):
    done = subprocess.run([sys.executable, __file__, str(tmp_path)], capture_output=True, text=True, timeout=90)
    assert "harness closed" in done.stdout, done.stderr[-2000:]
    bill: Counter[str] = Counter()
    (trial,) = go(tmp_path, bill)
    assert trial.outcome is Outcome.VALID
    assert bill == {"agent": 1, "judge": 1}


if __name__ == "__main__":  # the process `test_sigterm_...` terminates
    go(Path(sys.argv[1]), Counter(), act=lambda: os.kill(os.getpid(), signal.SIGTERM))


def test_a_trial_counts_its_dates_from_when_it_starts(tmp_path):
    """A trial that waited past midnight had yesterday's world on today's clock."""
    began = []

    @asynccontextmanager
    async def opened(trial):
        began.append(trial.task.now)
        async with harness()(trial) as agent:
            yield agent

    planned_on = datetime.now(UTC) - timedelta(days=3)
    evals = [evaluation([load_task(TASK, planned_on)], opened, judged())]
    bill: Counter[str] = Counter()
    (trial,) = campaign.run(
        evals, tmp_path, model=mock("agent", bill), judge=mock("judge", bill), budget_usd=10, reserve_usd=3, judge_usd=1
    )
    assert trial.outcome is Outcome.VALID
    assert began[0] - planned_on > timedelta(days=2)
    assert trial.attempts[-1].store[NOW] == began[0].isoformat()


def test_a_task_that_never_started_says_why(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", f"unix://{tmp_path}/none.sock")
    bill: Counter[str] = Counter()
    evals = [evaluation([load_task(TASK)], harness(), judged(), sandbox="docker")]
    (trial,) = campaign.run(
        evals, tmp_path / "log", model=mock("agent", bill), judge=mock("judge", bill),
        budget_usd=9, reserve_usd=3, judge_usd=1, retries=0,
    )  # fmt: skip
    assert trial.outcome is Outcome.MISSING and "Docker" in trial.detail


def test_a_stop_by_the_reserve_is_never_scored_as_the_agents(tmp_path):
    """The trial ends when a call might not fit, so a small reserve would otherwise read as a failed task."""

    @scorer(metrics=[accuracy()])
    def always():
        async def score(state, target) -> Score:
            return Score(value=0)

        return score

    bill: Counter[str] = Counter()
    evals = [evaluation([load_task(TASK)], harness(10), always())]
    (trial,) = campaign.run(
        evals, tmp_path, model=mock("agent", bill), judge=mock("judge", bill), budget_usd=9, reserve_usd=3, judge_usd=1
    )
    assert trial.outcome is Outcome.INVALID and "reserve more" in trial.detail


def test_a_resume_with_other_settings_is_refused_by_name(tmp_path):
    bill: Counter[str] = Counter()

    def again(model: str):
        evals = [evaluation([load_task(TASK)], harness(), judged(), name="h")]
        return campaign.run(
            evals, tmp_path, model=mock(model, bill), judge=mock("judge", bill),
            budget_usd=10, reserve_usd=3, judge_usd=1,
        )  # fmt: skip

    again("agent")
    paid = bill.copy()
    with pytest.raises(ValueError, match="the model .mockllm/agent."):
        again("other")
    assert bill == paid


@pytest.mark.parametrize("refused", [True, False], ids=["provider refuses", "agent is slow"])
def test_the_judge_is_told_when_a_provider_used_up_the_time(tmp_path, monkeypatch, refused):
    """A rate-limited agent looked to the judge like one that had been too slow."""

    class Refused(Exception):
        status_code = 429

    bill: Counter[str] = Counter()
    under_test, asked = mock("agent", bill), []
    set_model_info(
        "mockllm/panel", ModelInfo(cost=ModelCost(input=0, output=0, input_cache_write=0, input_cache_read=0))
    )
    api = type(under_test.api)
    generate = api.generate

    async def answers(self, input, tools, tool_choice, config):
        if "agent" not in self.model_name:
            asked.append(input)
            return await generate(self, input, tools, tool_choice, config)
        if refused:
            raise Refused
        await anyio.sleep(60)

    monkeypatch.setattr(api, "generate", answers)
    monkeypatch.setattr(api, "should_retry", lambda self, ex: isinstance(ex, Refused))
    campaign.run(
        [evaluation([load_task(TASK)], harness(), judge_panel(), deadline_s=4)], tmp_path, model=under_test,
        judge=mock("panel", bill, priced=False), budget_usd=9, reserve_usd=3, judge_usd=1, retries=0,
    )  # fmt: skip
    execution = json.loads(asked[0][1].text)["evidence"]["execution"]
    assert "limits stopped the trial" in execution["error"]
    assert ("provider refused calls" in execution["error"]) is refused


def test_a_call_with_an_image_holds_all_the_model_can_read():
    """A short link can name an image that costs far more than its characters."""
    cost = ModelCost(input=1_000_000, output=0, input_cache_write=0, input_cache_read=0)
    message = ChatMessageUser(content=[ContentImage(image="https://example.test/large.png")])
    call = BeforeModelGenerate("mockllm/sees", [message], [], "auto", GenerateConfig(max_tokens=1), None)
    set_model_info("mockllm/sees", ModelInfo(cost=cost, context_length=50_000))
    assert campaign.worst_case(call) == 50_000
    set_model_info("mockllm/sees", ModelInfo(cost=cost))
    with pytest.raises(LimitExceededError, match="context length"):
        campaign.worst_case(call)
