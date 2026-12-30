"""Compare two harnesses from their saved logs, on exactly the trials both were planned to run.

A pass-rate difference is given only when every planned trial has a verdict on both sides. Anything less is reported as
coverage, since the trials that went missing are rarely a random sample.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from inspect_ai.event import ModelEvent
from inspect_ai.log import list_eval_logs, read_eval_log

from parallax.campaign import Outcome, Trial, trials
from parallax.scenario import DEADLINE, LEFT_OUT, NOW, PLAN
from parallax.stats import paired_delta

Key = tuple[str, int]  # task id, repeat


@dataclass(frozen=True)
class Side:
    name: str
    model: str
    plan: dict[str, str]  # task id -> hash
    repeats: int
    trials: dict[Key, Trial]
    judge: str | None  # the one identity its verdicts were made under; None before any verdict
    deadline_s: float | None
    left_out: dict[str, str]  # selected tasks no side ran, and why


@dataclass(frozen=True)
class Comparison:
    left: Side
    right: Side
    paired: tuple[Key, ...]  # planned trials with a verdict on both sides
    planned: int
    delta: float | None  # left's pass rate minus right's, each task weighing the same; None unless all are paired
    interval: tuple[float, float] | None  # 95%, resampling whole tasks; None on a single task


def passed(trial: Trial) -> tuple[bool, str]:
    """A valid trial's verdict and the judge identity that gave it."""
    scores = trial.attempts[-1].scores or {}
    if len(scores) != 1:
        raise ValueError(
            f"{trial.sample}#{trial.repeat} has {len(scores)} scores; a comparison needs the judge's alone"
        )
    (score,) = scores.values()
    judge = (score.metadata or {}).get("judge_identity")
    if not judge or score.value not in (0, 1):
        raise ValueError(f"{trial.sample}#{trial.repeat} was not graded by the judge panel")
    return score.value == 1, str(judge)


def side(log_dir: Path, name: str) -> Side:
    """One harness's trials out of a campaign's logs."""
    heads = [read_eval_log(info, header_only=True).eval for info in list_eval_logs(str(log_dir))]
    mine = [e for e in heads if e.task == name]
    if not mine:
        raise ValueError(f"{log_dir} holds no {name!r}; it has {sorted({e.task for e in heads})}")
    if len({e.task_id for e in mine}) > 1:
        raise ValueError(f"{log_dir} holds more than one run of {name!r}")
    plans = [(e.metadata or {}).get(PLAN) for e in mine]
    if not plans[0] or any(p != plans[0] for p in plans):
        raise ValueError(f"{name!r} has no single plan: its tasks changed between attempts")
    found = {(t.sample, t.repeat): t for t in trials(log_dir) if t.task == mine[0].task_id}
    judges = {passed(t)[1] for t in found.values() if t.outcome is Outcome.VALID}
    if len(judges) > 1:
        raise ValueError(f"{name!r} was graded under {len(judges)} judge identities; grade every trial again under one")
    for (task, _), trial in found.items():
        if any((a.metadata or {}).get("task_hash") != plans[0].get(task) for a in trial.attempts):
            raise ValueError(f"{name!r} ran a version of {task} that its plan does not name")
    return Side(
        name=name,
        model=mine[0].model,
        plan=plans[0],
        repeats=max(e.config.epochs or 1 for e in mine),
        trials=found,
        judge=next(iter(judges), None),
        deadline_s=(mine[0].metadata or {}).get(DEADLINE),
        left_out=(mine[0].metadata or {}).get(LEFT_OUT, {}),
    )


def compare(left: Side, right: Side) -> Comparison:
    if (left.plan, left.repeats) != (right.plan, right.repeats):
        raise ValueError(f"{left.name} and {right.name} were not planned on the same tasks, versions and repeats")
    if left.deadline_s != right.deadline_s:
        raise ValueError(f"{left.name} and {right.name} were given different time limits")
    if left.judge and right.judge and left.judge != right.judge:
        raise ValueError(f"{left.name} and {right.name} were graded by different judges")
    planned = [(task, n) for task in left.plan for n in range(1, left.repeats + 1)]
    both = tuple(
        k for k in planned if all(k in s.trials and s.trials[k].outcome is Outcome.VALID for s in (left, right))
    )
    if not planned or len(both) < len(planned):
        return Comparison(left, right, both, len(planned), None, None)
    a: dict[str, list[float]] = defaultdict(list)
    b: dict[str, list[float]] = defaultdict(list)
    for key in both:
        a[key[0]].append(passed(left.trials[key])[0])
        b[key[0]].append(passed(right.trials[key])[0])
    delta, interval = paired_delta(a, b)
    # One task shows nothing about how tasks vary, so resampling it would give an interval of no width.
    return Comparison(left, right, both, len(planned), delta, interval if len(left.plan) > 1 else None)


def render(result: Comparison) -> str:
    """The comparison as Markdown. Results from a local log are what someone's machine recorded, and say so."""
    left, right = result.left, result.right
    lines = [f"| Trial | {left.name} | {right.name} |", "|---|---|---|"]
    for task in left.plan:
        for n in range(1, left.repeats + 1):
            lines.append(f"| {task} #{n} | {cell(left, (task, n))} | {cell(right, (task, n))} |")
    lines += ["", f"{len(result.paired)} of {result.planned} planned trials have a verdict on both sides."]
    if result.delta is None:
        lines.append("No difference is given, because the comparison is incomplete.")
    else:
        between = "no interval from one task"
        if result.interval is not None:
            low, high = (100 * v for v in result.interval)
            between = f"95% interval {low:+.1f} to {high:+.1f}"
        lines.append(f"{left.name} minus {right.name}: {100 * result.delta:+.1f} points ({between}).")
    moved = unknown = 0
    for key in result.paired:
        a, b = ran_on(left.trials[key]), ran_on(right.trials[key])
        if a is None or b is None:
            unknown += 1
        elif a != b:
            moved += 1
    if unknown:
        lines.append(f"Run dates are missing for {unknown} of those pairs.")
    if moved:
        lines.append(f"{moved} of those pairs ran on different days, so their tasks carried different dates.")
    lines += ["", *routing(left, right)]
    if left.model != right.model:
        lines.append(
            f"The models differ ({left.model}, {right.model}), so this compares products, not harnesses alone."
        )
    if dropped := left.left_out | right.left_out:
        lines += ["", "Selected but run by neither side:", *(f"- {task}: {why}" for task, why in dropped.items())]
    return "\n".join([*lines, "", "Unverified: read from local logs."])


def harnesses(log_dir: Path) -> list[str]:
    return sorted({read_eval_log(i, header_only=True).eval.task for i in list_eval_logs(str(log_dir))})


def summary(log_dir: Path) -> str:
    """Each harness's verdicts in one campaign, and every trial that did not pass, as Markdown."""
    lines = ["| Harness | Model | Pass | Fail | No verdict |", "|---|---|---|---|---|"]
    notes: list[str] = []
    for name in harnesses(log_dir):
        one = side(log_dir, name)
        cells = {(task, n): cell(one, (task, n)) for task in one.plan for n in range(1, one.repeats + 1)}
        ok, bad = (sum(c == v for c in cells.values()) for v in ("pass", "fail"))
        lines.append(f"| {name} | {one.model} | {ok} | {bad} | {len(cells) - ok - bad} |")
        for key, found in cells.items():
            if found != "pass":
                notes.append(f"- {name}, {key[0]} #{key[1]}: {found}{why(one.trials.get(key))}")
    return "\n".join([*lines, "", *notes]).rstrip()


def why(trial: Trial | None) -> str:
    if trial is None:
        return ""
    if trial.outcome is not Outcome.VALID:
        return f" ({trial.detail.splitlines()[0]})" if trial.detail else ""
    (score,) = (trial.attempts[-1].scores or {}).values()
    missed = [c["id"] for c in (score.metadata or {}).get("checks", []) if c["passed"] is False]
    return f" ({', '.join(missed)})" if missed else ""


def ran_on(trial: Trial) -> str | None:
    stamp = trial.attempts[-1].store.get(NOW)
    return stamp[:10] if stamp else None


def served(which: Side) -> Counter[tuple[str, str]]:
    """The model and host behind each call the product made, as the replies named them. A product that calls models
    itself leaves none here."""
    found: Counter[tuple[str, str]] = Counter()
    for trial in which.trials.values():
        for event in trial.attempts[-1].events if trial.attempts else []:
            if isinstance(event, ModelEvent) and event.role != "grader":
                reply = event.call.response if event.call else None
                found[event.output.model, str((reply or {}).get("provider") or "host not named")] += 1
    return found


def routing(left: Side, right: Side) -> list[str]:
    """What served each side, and whether that supports calling it one model."""
    lines, models = [], []
    for one in (left, right):
        found = served(one)
        models.append(sorted({model for model, _ in found}))
        parts = [
            f"{model} ({', '.join(f'{host} {n}' for (m, host), n in found.most_common() if m == model)})"
            for model in models[-1]
        ]
        lines.append(f"{one.name} was served by {'; '.join(parts) or 'models the logs do not show'}.")
    if left.model == right.model and (models[0] != models[1] or len(models[0]) != 1):
        lines.append(f"Both asked for {left.model}, but the logs do not show that it alone served both sides.")
    return lines


def cell(which: Side, key: Key) -> str:
    trial = which.trials.get(key)
    if trial is None:
        return Outcome.MISSING.value
    if trial.outcome is Outcome.VALID:
        return "pass" if passed(trial)[0] else "fail"
    return trial.outcome.value
