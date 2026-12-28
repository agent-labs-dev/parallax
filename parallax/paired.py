"""Compare selected outcomes from two runners against the same predeclared trials."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from parallax.models import Verdict
from parallax.stats import paired_delta


@dataclass(frozen=True)
class TrialKey:
    task_id: str
    task_hash: str
    repeat: int

    def __post_init__(self) -> None:
        if not self.task_id.strip() or not self.task_hash.strip() or type(self.repeat) is not int or self.repeat < 0:
            raise ValueError("expected a task ID, task hash and nonnegative repeat index")


@dataclass(frozen=True)
class Outcome:
    """One selected attempt. The identity covers both the judge and grading policy."""

    key: TrialKey
    verdict: Verdict
    judge_identity: str


@dataclass(frozen=True)
class Pair:
    key: TrialKey
    left: Verdict | None
    right: Verdict | None


@dataclass(frozen=True)
class Comparison:
    pairs: tuple[Pair, ...]
    paired: int
    delta: float | None
    interval: tuple[float, float] | None


def compare(
    plan: Iterable[TrialKey], left: Iterable[Outcome], right: Iterable[Outcome], *, judge_identity: str
) -> Comparison:
    """Return left minus right pass rate and task-clustered 95% interval for a complete plan.

    Each task has equal weight. Partial comparisons retain every planned pair in order,
    with None for absent outcomes. Select retries before calling this function.
    """
    keys = tuple(plan)
    if not keys or not judge_identity.strip():
        raise ValueError("expected a nonempty plan and judge identity")
    planned = set(keys)
    if len(planned) != len(keys):
        raise ValueError("duplicate planned trial")
    hashes: dict[str, str] = {}
    for key in keys:
        if hashes.setdefault(key.task_id, key.task_hash) != key.task_hash:
            raise ValueError(f"conflicting task hashes for {key.task_id}")

    def index(rows: Iterable[Outcome], side: str) -> dict[TrialKey, Verdict]:
        selected = {}
        for row in rows:
            if row.key not in planned:
                raise ValueError(f"{side} outcome outside plan: {row.key}")
            if row.key in selected:
                raise ValueError(f"duplicate {side} outcome: {row.key}")
            if row.judge_identity != judge_identity:
                raise ValueError(f"{side} judge identity mismatch: {row.key}")
            selected[row.key] = Verdict(row.verdict)
        return selected

    a, b = index(left, "left"), index(right, "right")
    pairs = tuple(Pair(k, a.get(k), b.get(k)) for k in keys)
    scores_a: dict[str, list[float]] = defaultdict(list)
    scores_b: dict[str, list[float]] = defaultdict(list)
    valid = (Verdict.PASS, Verdict.FAIL)
    paired = 0
    for pair in pairs:
        if pair.left in valid and pair.right in valid:
            paired += 1
            scores_a[pair.key.task_id].append(float(pair.left == Verdict.PASS))
            scores_b[pair.key.task_id].append(float(pair.right == Verdict.PASS))
    if paired < len(keys):
        return Comparison(pairs, paired, None, None)
    delta, interval = paired_delta(scores_a, scores_b)
    return Comparison(pairs, paired, delta, interval)
