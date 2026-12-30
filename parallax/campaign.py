"""Run a planned set of trials on Inspect's `eval_set` inside a hard dollar cap, and read back what became of each.

Inspect schedules, retries, resumes and logs. This module adds what it lacks: a spend cap that covers judges and
survives a crash, SIGTERM cleanup, and an account of every planned trial, since Inspect's own summaries leave some out.
"""

from __future__ import annotations

import math
import secrets
import signal
import sys
import time
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TypeGuard

from inspect_ai import Task as Eval
from inspect_ai import eval_set, task_with
from inspect_ai.event import ModelEvent
from inspect_ai.hooks import (
    BeforeModelGenerate,
    Hooks,
    ModelCacheUsageData,
    ModelRetry,
    ModelUsageData,
    SampleAttemptEnd,
    SampleScoring,
    hooks,
)
from inspect_ai.log import EvalSample, list_eval_logs, read_eval_log, transcript
from inspect_ai.model import ContentAudio, ContentDocument, ContentImage, ContentVideo, Model, get_model_info
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.util import LimitExceededError, store

from parallax.budget import CampaignBudget, Hold, total_usd
from parallax.scenario import ACCOUNT, COMPLETE, DEADLINE, LEFT_OUT, PLAN, REFUSED

ADMITTED = "parallax:admitted"
MEDIA = ContentImage | ContentAudio | ContentVideo | ContentDocument
# What a resume may not change, as its error names it.
SETTLED = {
    PLAN: "the tasks, or their versions",
    DEADLINE: "--deadline",
    LEFT_OUT: "the tasks left out",
    ACCOUNT: "--account",
}
# OpenRouter never bills an error with no output. Inspect reports a refusal only when it asks
# again, so a call's last one stays booked at its worst case. A gateway's timeout (504, 52x) may hide a billed reply.
UNBILLED = frozenset([*range(400, 500), 500, 502, 503])


def refused(message: str) -> LimitExceededError:
    """The one exception Inspect lets a hook stop a model call with."""
    return LimitExceededError("custom", value=0, limit=0, message=message)


def dollars(value: object) -> TypeGuard[float]:
    # A JSON boolean is an int in Python. An oversized JSON integer need not fit a float.
    return isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value <= sys.float_info.max


@dataclass
class Purse:
    """One attempt's share of the campaign. A call holds its worst case first, so no call can overspend it."""

    hold: Hold
    ceiling: float  # what the agent may spend; raised to the whole reservation once scoring starts
    spent: float = 0.0
    calls: dict[str, float] = field(default_factory=dict)

    @property
    def committed(self) -> float:
        return self.spent + total_usd(self.calls.values())

    def open(self, usd: float) -> str:
        if not dollars(usd):
            raise refused("a call needs a nonnegative, finite dollar limit")
        if self.committed + usd > self.ceiling + 1e-9:
            # What a call might cost decides this, not what the agent did, so it is never the agent's failure.
            raise refused(
                f"the trial's ${self.ceiling:g} cannot hold another ${usd:g}: reserve more for each trial, in a new directory"
            )
        call = secrets.token_hex(8)
        self.calls[call] = usd
        return call

    def settle(self, call: str | None, usd: float) -> None:
        self.calls.pop(call or "", None)
        self.spent += usd


@dataclass
class Campaign:
    budget: CampaignBudget
    judge_usd: float
    purses: dict[str, Purse] = field(default_factory=dict)  # sample uuid -> its open attempt


_campaign: Campaign | None = None  # Inspect builds hooks itself, so the running campaign can only reach them here
_sample: ContextVar[str] = ContextVar("parallax_sample")
_call: ContextVar[str | None] = ContextVar("parallax_call", default=None)


def purse() -> Purse:
    # a scorer sees the sample's store but not the solver's context; an `@subtask` the reverse
    sample = _sample.get("") or store().get(ADMITTED)
    found = _campaign.purses.get(sample) if _campaign else None
    if found is None:
        raise refused("a model was called outside an admitted trial")
    return found


@solver
def admit() -> Solver:
    """Hold one trial's reservation, waiting for room; a campaign with none left errors the trial, never scores it."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        assert _campaign is not None
        hold = await _campaign.budget.reserve(f"{state.sample_id}#{state.epoch}")
        _campaign.purses[state.uuid] = Purse(hold, hold.amount_usd - _campaign.judge_usd)
        _sample.set(state.uuid)
        store().set(ADMITTED, state.uuid)
        return state

    return solve


@contextmanager
def remote_spend(max_usd: float | None = None) -> Generator[list[float]]:
    """Hold `max_usd`, or all the agent has left, for a product that bills its own calls; append what it reports.
    No report costs the maximum."""
    trial, bill = purse(), []
    held = max(0.0, trial.ceiling - trial.committed) if max_usd is None else max_usd
    call = trial.open(held)
    complete = False
    try:
        yield bill
        complete = True
    finally:
        # A partial bill can establish higher spend, but cannot release money. Keep the original
        # error on a failed call, even when the receipt it left is malformed.
        amounts = [cost for cost in bill if dollars(cost)]
        total = total_usd(amounts)
        valid = len(amounts) == len(bill) and math.isfinite(total)
        if complete and valid and bill:
            trial.settle(call, total)
        else:
            trial.calls[call] = max(held, total)
    if not valid:
        raise refused("the remote product reported an invalid dollar amount")
    if total > held + 1e-9:
        raise refused(f"the remote product reported ${total:g} against its ${held:g} limit")


def worst_case(data: BeforeModelGenerate) -> float:
    info = get_model_info(data.model_name)
    cost = info.cost if info else None
    output = data.config.max_tokens or (info.output_tokens if info else None)
    if cost is None or output is None:
        raise refused(f"{data.model_name} has no known price or output limit")
    tokens = sum(len(m.model_dump_json().encode()) for m in [*data.input, *data.tools])  # a token is a byte or more
    if any(isinstance(c, MEDIA) for m in data.input if isinstance(m.content, list) for c in m.content):
        # Except in an image or a file, whose tokens follow its pixels or pages: hold all that the model can read.
        if info is None or info.context_length is None:
            raise refused(f"{data.model_name} has no known context length, so a call with an image has no known price")
        tokens = max(tokens, info.context_length)
    output *= data.config.num_choices or 1
    return (tokens * max(cost.input, cost.input_cache_write, cost.input_cache_read) + output * cost.output) / 1e6


def charged(data: ModelUsageData) -> float | None:
    """What OpenRouter says the call cost, or else its tokens at the price it was held at: the dearest host's."""
    event = next((e for e in reversed(transcript().events) if e.uuid == data.event_id), None)
    reply = event.call.response if isinstance(event, ModelEvent) and event.call else None
    usage = (reply or {}).get("usage")
    # On the user's own key at a host, the report is OpenRouter's fee without the host's bill.
    if isinstance(usage, dict) and usage.get("is_byok") is False and dollars(cost := usage.get("cost")):
        return cost
    fallback = data.usage.total_cost
    return fallback if dollars(fallback) else None


@hooks(name="parallax_campaign", description="Keeps every model call, judges included, inside the campaign's budget.")
class Spend(Hooks):
    def enabled(self) -> bool:
        return _campaign is not None

    async def on_before_model_generate(self, data: BeforeModelGenerate) -> None:
        _call.set(None)
        try:
            _call.set(purse().open(worst_case(data)))
        except LimitExceededError:
            raise
        except Exception as exc:  # Inspect logs any other hook error and sends the call anyway
            raise refused(f"the budget could not price a call: {exc!r}") from exc

    async def on_model_retry(self, data: ModelRetry) -> None:
        if data.status_code in UNBILLED:
            purse().settle(_call.get(), 0.0)
        store().set(REFUSED, [*store().get(REFUSED, []), [time.time(), data.wait_time]])

    async def on_model_usage(self, data: ModelUsageData) -> None:
        # Without a usable price, leave this call's worst case outstanding.
        if (cost := charged(data)) is not None:
            purse().settle(_call.get(), cost)

    async def on_model_cache_usage(self, data: ModelCacheUsageData) -> None:
        purse().settle(_call.get(), 0.0)

    async def on_sample_scoring(self, data: SampleScoring) -> None:
        if _campaign and (trial := _campaign.purses.get(data.sample_id)):
            trial.ceiling = trial.hold.amount_usd

    async def on_sample_attempt_end(self, data: SampleAttemptEnd) -> None:
        if _campaign and (trial := _campaign.purses.pop(data.sample_id, None)):
            # The journal stores finite amounts, including a lower bound for an unrepresentable bill.
            total = trial.committed
            await _campaign.budget.settle(
                trial.hold, min(sys.float_info.max, total), estimated=bool(trial.calls) or not math.isfinite(total)
            )


@contextmanager
def sigterm_as_interrupt() -> Generator[None]:
    """Inspect cleans up on Ctrl-C alone: a plain SIGTERM would leave containers and skip every `finally`."""
    previous = signal.signal(signal.SIGTERM, lambda *_: signal.raise_signal(signal.SIGINT))
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def run(
    evals: Iterable[Eval],
    log_dir: Path,
    *,
    model: str | Model,
    judge: str | Model | Sequence[Model],
    budget_usd: float,
    reserve_usd: float,
    judge_usd: float,
    retries: int = 1,
    max_samples: int = 4,
) -> list[Trial]:
    """Run or resume the campaign in `log_dir`. `judge_usd` is the part of each reservation an agent cannot spend."""
    global _campaign
    if not 0 <= judge_usd < reserve_usd:
        raise ValueError("the judge's share must be smaller than the trial's reservation")
    evals = list(evals)
    asked = {e.name: e.metadata or {} for e in evals}
    judges = [judge] if isinstance(judge, str | Model) else list(judge)
    earlier = list_eval_logs(str(log_dir)) if log_dir.exists() else []
    for info in earlier:
        saved = read_eval_log(info, header_only=True).eval
        if saved.task not in asked:
            continue
        kept = saved.metadata or {}  # Inspect compares task ids alone, and names its own flags when it refuses
        changed = [SETTLED.get(k, k) for k, v in asked[saved.task].items() if kept.get(k) != v]
        if saved.model != str(model):
            changed.append(f"the model ({saved.model})")
        panel = (saved.model_roles or {}).get("grader", [])
        if [m.model for m in (panel if isinstance(panel, list) else [panel])] != list(map(str, judges)):
            changed.append("the judges")
        if changed:
            raise ValueError(f"{log_dir} was started with other settings: {', '.join(changed)}. Start a new directory")
    if _campaign is not None:
        raise RuntimeError("a campaign is already running in this process")
    journal = log_dir / "budget.jsonl"
    if earlier and not (journal.exists() and journal.read_text().strip()):
        raise ValueError(f"{log_dir} holds logs but not their budget.jsonl, so what they spent is unknown")
    with CampaignBudget(budget_usd, reserve_usd, journal) as budget, sigterm_as_interrupt():
        _campaign = Campaign(budget, judge_usd)
        try:
            eval_set(
                [task_with(e, setup=admit()) for e in evals],
                log_dir=str(log_dir),
                model=model,
                model_roles={"grader": judges},
                retry_attempts=retries,
                retry_cleanup=False,  # a failed attempt's log is evidence
                retry_on_error=0,  # Inspect's in-place retry drops the failed attempt's messages and spend
                score_on_error=False,
                max_samples=max_samples,
                log_model_api=True,  # by default only the first replies are kept, and with them what each call cost
            )
        finally:
            _campaign = None
        if budget.failed:  # Inspect logs a hook's error and carries on
            raise RuntimeError(f"the spend journal at {journal} could not be written") from budget.failed
    return trials(log_dir)


class Outcome(StrEnum):
    VALID = "valid"
    INVALID = "invalid"  # says nothing about the harness: a fault, a limit, or a judge that gave no verdict
    MISSING = "missing"  # planned, but no attempt was logged


@dataclass(frozen=True)
class Trial:
    """One planned trial: every attempt at it, oldest first, judged by its latest."""

    task: str  # Inspect's task id: stable across retries and resumes
    sample: str
    repeat: int
    attempts: tuple[EvalSample, ...]
    outcome: Outcome
    detail: str = ""


def trials(log_dir: Path) -> list[Trial]:
    """Every trial the logs planned, so none is dropped because Inspect did not score it."""
    planned: dict[tuple[str, str, int], None] = {}
    attempts: dict[tuple[str, str, int], dict[str, EvalSample]] = {}
    faults: dict[str, str] = {}  # what stopped a whole task before its first trial, such as no Docker
    for info in list_eval_logs(str(log_dir)):
        log = read_eval_log(info)
        task = log.eval.task_id
        if log.error:
            faults[task] = log.error.message
        for sample in log.eval.dataset.sample_ids or []:
            planned.update({(task, str(sample), n): None for n in range(1, (log.eval.config.epochs or 1) + 1)})
        for s in log.samples or []:
            seen = attempts.setdefault((task, str(s.id), s.epoch), {})
            # a retry's log copies the samples it reuses; an invalidated copy is the later word on that attempt
            if s.uuid and (s.uuid not in seen or s.invalidation):
                seen[s.uuid] = s
    found = []
    for key in sorted(planned):
        tries = tuple(sorted(attempts.get(key, {}).values(), key=lambda s: s.started_at or ""))
        outcome, detail = classify(tries[-1]) if tries else (Outcome.MISSING, faults.get(key[0], "never logged"))
        found.append(Trial(*key, tries, outcome, detail))
    return found


def classify(sample: EvalSample) -> tuple[Outcome, str]:
    # Faults come before scores: rescoring a log gives a faulted sample a score of zero.
    if sample.invalidation:
        return Outcome.INVALID, f"invalidated: {sample.invalidation.reason}"
    if sample.error:
        return Outcome.INVALID, sample.error.message
    if sample.limit and sample.limit.type in ("custom", "operator"):  # ours for a model with no price, or a person
        return Outcome.INVALID, f"stopped: {sample.limit.reason}"
    if not sample.store.get(COMPLETE) and not sample.limit:  # a scorer decides whose fault any other limit was
        return Outcome.INVALID, "did not finish"
    if not sample.scores:
        return Outcome.INVALID, "not scored"
    for score in sample.scores.values():
        value = score.value
        leaves = value.values() if isinstance(value, Mapping) else value if isinstance(value, list) else [value]
        if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in leaves):
            return Outcome.INVALID, score.reason or "unscored"
    return Outcome.VALID, ""
