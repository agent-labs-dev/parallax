"""Trial transcripts, redaction and the result recorded for a single attempt."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from parallax.grading import score
from parallax.models import (
    ENVIRONMENT_INTERRUPTION,
    ApprovalAnswer,
    CheckResult,
    CostSource,
    Evidence,
    JsonObject,
    LatencySplit,
    Step,
    Timing,
    TrajectoryStatus,
    TrialFlag,
    TrialResult,
    TurnInput,
    Usage,
    Verdict,
    WebIsolation,
)
from parallax.planning import TrialPlan
from parallax.task import LITE, members
from parallax.track.rows import is_validity_control

_SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET", re.IGNORECASE)
_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"\bghp_[A-Za-z0-9]{8,}"),
)
_MIN_SECRET_LEN = 8  # shorter env values ("1", "yes") would redact ordinary words
_DATE_SUFFIX = re.compile(r"-(?:\d{8}|\d{4}-\d{2}-\d{2})$")
_JSON_LAYERS = 3
REDACTED = "[REDACTED]"


def secret_values(extra: Sequence[str] = ()) -> tuple[str, ...]:
    host = (v for k, v in os.environ.items() if _SECRET_NAME.search(k) and len(v) >= _MIN_SECRET_LEN)
    return tuple(sorted({*host, *(s for s in extra if len(s) >= _MIN_SECRET_LEN)}, key=len, reverse=True))


def redact(text: str, secrets_: Sequence[str] = ()) -> str:
    for value in secrets_:
        # A secret holding a quote, backslash or newline is escaped once per JSON layer it sits in, and a judge's prompt
        # is evidence JSON inside messages JSON inside the grade's own.
        form = value
        for _ in range(_JSON_LAYERS + 1):
            text = text.replace(form, REDACTED)
            form = json.dumps(form, ensure_ascii=False)[1:-1]
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(REDACTED, text)
    return text


def normalise_model(model: str) -> str:
    """Provider prefix (`provider/` or `provider:`) and date suffix stripped, so
    `anthropic/claude-x-20250101` == `anthropic:claude-x` == `claude-x`."""
    return _DATE_SUFFIX.sub("", re.split(r"[/:]", model)[-1].lower())


def model_flags(model: str | None, actual: Sequence[str], unobserved: bool) -> frozenset[TrialFlag]:
    """What the served models say about the requested one. `actual` holds only models a response
    named, so a request that no response answered with a model name is `unobserved`, never a match."""
    if model is None:
        return frozenset()
    flags: set[TrialFlag] = set()
    if unobserved or not actual:
        flags.add(TrialFlag.MODEL_UNOBSERVED)
    if any(normalise_model(a) != normalise_model(model) for a in actual):
        flags.add(TrialFlag.MODEL_MISMATCH)
    return frozenset(flags)


@dataclass(frozen=True)
class TrialRun:
    result: TrialResult
    evidence: Evidence | None
    # What grading the trial cost in USD; None when a judge call had no price.
    judge_cost_usd: float | None = 0.0
    # The agent's reply to each turn, scrubbed of the trial's and the run's secrets, for the live feed.
    answers: tuple[str, ...] = ()

    def spent(self) -> float | None:
        """The trial's whole spend, the harness's and its judges'; None when either is unknown. A validity control
        runs no model, so it spends nothing, though its row shows its cost as unreported rather than $0."""
        r = self.result
        harness = 0.0 if is_validity_control(r.harness_kind, r.model) else r.cost_usd
        if harness is None or self.judge_cost_usd is None:
            return None
        return harness + self.judge_cost_usd


@dataclass
class Transcript:
    answers: list[str]
    delivered_turns: list[TurnInput] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    usage: list[Usage] = field(default_factory=list)
    actual_models: list[str] = field(default_factory=list)
    status: TrajectoryStatus = TrajectoryStatus.COMPLETED
    error: str | None = None
    ttft_ms: int | None = None
    boot_ms: int = 0
    notes: list[str] = field(default_factory=list)
    extra: JsonObject = field(default_factory=dict)
    turn_latency_ms: list[int] = field(default_factory=list)
    turn_split: list[LatencySplit | None] = field(default_factory=list)
    flags: set[TrialFlag] = field(default_factory=set)  # reported by the harness
    approvals: list[ApprovalAnswer] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)  # reported by the harness
    timing: Timing | None = None  # reported by the harness (`protocols.TrialTiming`)
    costs: dict[str, float | None] = field(default_factory=dict)  # reported by the harness (`protocols.TrialCosts`)
    details: JsonObject = field(default_factory=dict)  # reported by the harness (`protocols.TrialDetails`)
    trace_links: list[str] = field(default_factory=list)  # reported by the harness (`protocols.TrialTraceLinks`)

    @property
    def interrupted(self) -> bool:
        """The harness reported that the environment, not the agent, ended the trial (`ENVIRONMENT_INTERRUPTION`)."""
        return (
            self.status is TrajectoryStatus.HARNESS_ERROR
            and self.error is not None
            and self.error.startswith(ENVIRONMENT_INTERRUPTION)
        )

    @property
    def agent_ms(self) -> int | None:
        return sum(self.turn_latency_ms) if self.turn_latency_ms else None

    @property
    def latency_split(self) -> LatencySplit | None:
        return summed_split(self.turn_split)


def summed_split(turns: Sequence[LatencySplit | None]) -> LatencySplit | None:
    """A trial's split: its turns' summed per field; a field any turn lacks is unknown, not partial."""
    if not turns or any(t is None for t in turns):
        return None
    known = [t for t in turns if t is not None]

    def total(values: list[int | None]) -> int | None:
        return None if None in values else sum(v or 0 for v in values)

    return LatencySplit(
        server_ms=total([t.server_ms for t in known]),
        answer_ms=total([t.answer_ms for t in known]),
        exit_ms=total([t.exit_ms for t in known]),
        settle_ms=total([t.settle_ms for t in known]),
    )


def result_row(
    plan: TrialPlan,
    *,
    verdict: Verdict,
    invalid_reason: str | None,
    na_reason: str | None,
    status: TrajectoryStatus | None,
    checks: tuple[CheckResult, ...],
    usage: tuple[Usage, ...],
    cost_source: CostSource,
    actual: tuple[str, ...],
    unobserved: bool,
    timings: tuple[int | None, int | None, int | None, int | None],  # boot, ttft, wall, agent
    judge: tuple[str, ...],
    same_family: bool,
    web: WebIsolation,
    rel_dir: str | None,
    harness_flags: frozenset[TrialFlag] = frozenset(),
    split: LatencySplit | None = None,
    metrics: dict[str, float] | None = None,
    reported: Transcript | None = None,
    judge_identity: str | None = None,
    judged_score: float | None = None,
    grade_ms: int | None = None,
) -> TrialResult:
    """`reported`: the transcript whose harness-reported timing, cost components and details the row carries.
    `judged_score`: a published judge's own score, which replaces the checks' weighted fraction."""
    task, hp = plan.task, plan.harness
    boot, ttft, wall, agent = timings
    # A harness that reports its cost by component reports all of it: the components are the trial's cost, unknown
    # when any one is. Otherwise the cost is the usage's.
    components = reported.costs if reported is not None else {}
    costs = list(components.values()) if components else [u.cost_usd for u in usage]
    timing = reported.timing if reported is not None else None
    flags = model_flags(plan.model, actual, unobserved) | harness_flags
    if hp.info.credential_env:
        flags |= {TrialFlag.NATIVE_CREDENTIAL}
    return TrialResult.model_validate(
        {
            "key": plan.key, "task_id": task.id, "task_version": task.meta.version, "task_hash": task.hash,
            "harness": hp.name, "harness_version": hp.version or "unavailable", "harness_kind": hp.info.kind,
            "config_hash": hp.config_hash, "model": plan.model, "actual_models": actual,
            "repeat": plan.repeat, "verdict": verdict, "xfail": task.meta.xfail is not None,
            "score": judged_score if judged_score is not None else score(checks) if checks else 0.0, "invalid_reason": invalid_reason, "na_reason": na_reason,
            "status": status, "checks": checks, "usage": usage,
            "cost_usd": None if not costs or any(c is None for c in costs) else sum(c for c in costs if c is not None),
            "cost_source": cost_source, "boot_ms": boot, "ttft_ms": ttft, "wall_ms": wall, "agent_ms": agent,
            "latency_split": split, "judge": judge,
            "judge_same_family": same_family, "web_isolation": web, "maturity": task.meta.maturity,
            "split": task.meta.split, "area": task.meta.area, "lite": task.id in members(LITE), "dir": rel_dir,
            "flags": flags, "metrics": metrics or {}, "attempt": plan.attempt,
            "timing_basis": timing.basis if timing is not None else None,
            "timing_breakdown": timing.breakdown if timing is not None else {},
            "cost_by_component": {k: v for k, v in components.items() if v is not None}, "details": reported.details if reported is not None else {},
            "trace_links": reported.trace_links if reported is not None else (),
            "judge_identity": judge_identity,
            "grade_ms": grade_ms,
        }
    )  # fmt: skip
