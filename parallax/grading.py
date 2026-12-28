"""Shared grading decisions, scoring, judge setup and evidence helpers.

These functions grade recorded evidence and never schedule or execute a trial, so controls,
replay and regrading can use them without importing the runner.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import assert_never

from pydantic import JsonValue

from parallax.harnesses.parsers import turn_answer
from parallax.judge import JudgeConfig, JudgePanel, config_from_env, panel_from_env
from parallax.models import (
    ENVIRONMENT_INTERRUPTION,
    CheckResult,
    Step,
    StepKind,
    TrajectoryStatus,
    Verdict,
)

# A run that ended with one of these statuses faulted in execution on any harness; the row's `status` says so.
EXECUTION_FAULTS = frozenset({TrajectoryStatus.HARNESS_ERROR, TrajectoryStatus.TIMEOUT, TrajectoryStatus.OVER_BUDGET})

NO_TOOL_TRACE = "no_tool_trace"  # trajectory.extra marker: the harness's parser cannot report tool calls


def tool_diagnostics(steps: Sequence[Step]) -> list[JsonValue]:
    """The harness tool steps every judge reads, from a live run or a saved trajectory alike."""
    return [s.model_dump(mode="json") for s in steps if s.kind is StepKind.TOOL_CALL]


def trace_evidence(steps: Sequence[Step], extra: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """The execution entry holding the tool trace; absent when the harness exposes none, so an empty trace is never
    mistaken for a complete one."""
    return {} if extra.get(NO_TOOL_TRACE) else {"tool_diagnostics": tool_diagnostics(steps)}


def decide(
    na_reason: str | None,
    invalid_reasons: Sequence[str],
    status: TrajectoryStatus | None,
    checks: Sequence[CheckResult],
    *,
    execution_valid: bool | None = None,
) -> tuple[Verdict, str | None]:
    """NA > INVALID > FAIL > PASS; returns the verdict and, for INVALID, its reason."""
    if na_reason is not None:
        return Verdict.NA, None
    missing = [
        c.detail if c.detail.startswith(ENVIRONMENT_INTERRUPTION) else f"{c.id}: {c.detail}"
        for c in checks
        if c.passed is None and not c.advisory
    ]
    reasons = [*invalid_reasons, *missing]
    if execution_valid is False:
        reasons.insert(0, "semantic judge rejected execution validity")
    if (
        status in EXECUTION_FAULTS
        and execution_valid is not True
        and reasons
        and not any(r.startswith(ENVIRONMENT_INTERRUPTION) for r in reasons)
    ):
        # An undecided check beside a faulted run: keep the fault, so the row says why it measured nothing. A reported
        # site outage already names its cause.
        reasons.insert(0, f"execution incomplete: {status.value}")
    if status is TrajectoryStatus.BOOT_ERROR:
        reasons.insert(0, "boot_error")
    if reasons:
        return Verdict.INVALID, "; ".join(reasons)
    match status:
        case TrajectoryStatus.HARNESS_ERROR | TrajectoryStatus.TIMEOUT | TrajectoryStatus.OVER_BUDGET:
            if execution_valid is not True:
                return Verdict.INVALID, f"execution incomplete: {status.value}; attribution requires semantic judging"
        case TrajectoryStatus.COMPLETED:
            pass
        case TrajectoryStatus.BOOT_ERROR | None:
            raise ValueError(f"a graded trial needs a run status, got {status}")
        case _:
            assert_never(status)
    gates_pass = all(c.passed is True for c in checks if c.gate and not c.advisory)
    return (Verdict.PASS if gates_pass else Verdict.FAIL), None


def score(checks: Sequence[CheckResult]) -> float:
    """Weighted fraction of non-advisory checks passed (partial credit)."""
    counted = [c for c in checks if not c.advisory]
    total = sum(c.weight for c in counted)
    if not counted:
        return 0.0
    if total <= 0:
        raise ValueError("non-advisory check weights sum to zero; partial credit is undefined")
    return sum(c.weight for c in counted if c.passed is True) / total


def judge_setup(models: Sequence[str]) -> tuple[JudgePanel | None, JudgeConfig | None]:
    panel = JudgePanel(models=tuple(models)) if models else panel_from_env()
    if panel is None:
        return None, None
    return panel, config_from_env()


def final_message(answer: str, steps: Sequence[Step]) -> str:
    """A turn's closing message: the run of message steps after the turn's last tool step that
    the answer ends with. Adapters build the answer with `turn_answer` over message texts, so the
    run is the text written after the last tool call, even when it spans several text blocks;
    requiring the suffix skips message steps that are not assistant text (CLI notices, a remote
    product's status lines, sub-agent text). An adapter that reports no such step (the oracle,
    a remote product's final message, hermes) delivers the reply as a single message, so the answer is it."""
    body = answer.strip()
    run: list[str] = []
    for s in reversed(steps):
        if s.kind is not StepKind.MESSAGE:
            if run:
                break
            continue
        text = (s.output or "").strip()
        if text and body.endswith(turn_answer([text, *run])):
            run.insert(0, text)
    return turn_answer(run) if run else body


def turn_finals(answers: Sequence[str], steps: Sequence[Step]) -> tuple[str, ...]:
    """The one producer of `Evidence.finals`, for live trials and saved trajectories alike."""
    return tuple(final_message(a, [s for s in steps if s.turn == i]) for i, a in enumerate(answers, start=1))
