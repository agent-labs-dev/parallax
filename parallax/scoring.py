"""The judge panel as an Inspect scorer. It reads the saved sample alone, so a log can be graded again at any time."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from inspect_ai.scorer import Score, Scorer, Target, accuracy, scorer, stderr
from inspect_ai.solver import TaskState

from parallax import judge
from parallax.models import (
    ApprovalAnswer,
    CheckResult,
    CommandOutcome,
    Evidence,
    JsonObject,
    StepKind,
    StepsCheck,
    Task,
    TurnInput,
)
from parallax.scenario import (
    APPROVALS,
    COMPLETE,
    ENDED,
    EVIDENCE,
    FILES,
    PRODUCT,
    REFUSED,
    RUN_DATE,
    TURNS,
    VERIFIED,
    evidence,
    planned,
)
from parallax.semantic import grade
from parallax.workspace import restore, snapshot_turns

STOPPED = "The run's own limits stopped the trial before the agent finished."
# A provider's outage would otherwise read as an agent too slow to finish.
WAITED_ON = " Its model provider refused calls, and the waits before asking again took {:.0f} seconds of it."


def waited(refusals: Sequence[tuple[float, float]], ended: float) -> float:
    """The seconds at least one refused call was waiting, up to the trial's end. Calls made side by side wait together."""
    total, until = 0.0, 0.0
    for at, wait in sorted(refusals):
        end = min(at + wait, ended)
        total += max(0.0, end - max(at, until))
        until = max(until, end)
    return total


def record(state: TaskState, task: Task, scratch: Path) -> tuple[Evidence, JsonObject]:
    """The trial as the judge reads it: its evidence, its saved files put back under `scratch`, and how it ran."""
    turns: list[JsonObject] = state.store.get(TURNS, [])
    calls = [s for t in turns for s in t["steps"] if s["kind"] == StepKind.TOOL_CALL]  # ty: ignore[not-iterable, not-subscriptable, invalid-argument-type]
    seeded = task.path / "environment" / "files"
    files = {turn: restore(archive, scratch / turn) for turn, archive in state.store.get(FILES, {}).items()}
    final = files.get("final")
    # nothing changed the files after the trial's last turn, so a turn it never reached reads the final ones
    after = {n: files.get(str(n), final) for n in snapshot_turns(task)}
    cards = state.store.get(APPROVALS)
    ev = Evidence(
        delivered_turns=tuple(TurnInput.model_validate(t["input"]) for t in turns),
        answers=tuple(str(t["answer"]) for t in turns),
        world=evidence(state),
        workspace=final,
        turn_workspaces={n: root for n, root in after.items() if root is not None},
        seed_files=seeded if seeded.is_dir() else None,
        verify={k: CommandOutcome.model_validate(v) for k, v in state.store.get(VERIFIED, {}).items()},
        persona_tz=task.world.user.timezone,
        approvals=None if cards is None else tuple(ApprovalAnswer.model_validate(c) for c in cards),
    )
    done = bool(state.store.get(COMPLETE))
    lost = waited(state.store.get(REFUSED, []), state.store.get(ENDED, 0.0))
    execution: JsonObject = {
        "status": "completed" if done else "stopped",
        "error": None if done else STOPPED + (WAITED_ON.format(lost) if lost >= 1 else ""),
        "run_date": state.store.get(RUN_DATE),
        # An agent that reported no tool step at all may simply not report them, so its trace is left out, not empty.
        **({"tool_diagnostics": calls} if calls else {}),
    }
    return ev, execution


def without_steps(task: Task) -> Task:
    """The task as a control is graded: a control has no product, so it has no steps for a `steps` check to read."""
    kept = tuple(c for c in task.checks.checks if not isinstance(c, StepsCheck))
    return task.model_copy(update={"checks": task.checks.model_copy(update={"checks": kept})})


def partial(checks: tuple[CheckResult, ...]) -> float:
    """The weighted fraction of checks that passed."""
    total = sum(c.weight for c in checks)
    return sum(c.weight for c in checks if c.passed) / total if total else 0.0


@scorer(metrics=[accuracy(), stderr()])
def judged(steps: bool = True) -> Scorer:
    """Pass or fail from the judge panel, or unscored when the trial or the judges cannot support a verdict."""

    async def score(state: TaskState, target: Target) -> Score:
        if state.store.get(EVIDENCE) is None:
            return Score.unscored(reason="no_evidence", explanation="the trial left no world evidence")
        task = planned(state) if steps else without_steps(planned(state))
        with TemporaryDirectory(prefix="parallax-files-") as scratch:
            ev, execution = record(state, task, Path(scratch))
            graded = await grade(task, ev, execution, state.store.get(PRODUCT))
        vendors = {judge.vendor(c.model) for j in graded.judgments for c in j.calls}
        metadata = {
            "judge_identity": judge.identity(),
            "score": partial(graded.checks),
            "same_vendor": judge.vendor(str(state.model)) in vendors,  # a judge and an agent from one maker
            "checks": [c.model_dump(mode="json") for c in graded.checks],
            "judgments": [j.model_dump(mode="json") for j in graded.judgments],
        }
        if undecided := [f"{c.id}: {c.detail}" for c in graded.checks if c.passed is None]:
            return Score.unscored(reason="undecided", explanation="; ".join(undecided), metadata=metadata)
        return Score(value=int(all(c.passed for c in graded.checks if c.gate)), metadata=metadata)

    return score
