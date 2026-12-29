"""Statistics for comparing runs: pass^k, task-clustered bootstrap, paired deltas.

Stdlib only. Every resampling routine takes an explicit seed so a comparison is reproducible.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Callable, Mapping, Sequence


def quantile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile (numpy's default method), so p50/p90 match what readers expect."""
    if not values:
        raise ValueError("quantile of an empty sequence")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def cluster_bootstrap(
    per_task: Mapping[str, Sequence[float]],
    stat: Callable[[Sequence[Sequence[float]]], float],
    b: int = 10_000,
    seed: int = 0,
) -> tuple[float, float]:
    """95% percentile CI of `stat`, resampling whole tasks (clusters) so repeats of one task stay together."""
    clusters = [per_task[t] for t in sorted(per_task)]
    if not clusters or any(len(c) == 0 for c in clusters):
        raise ValueError("cluster_bootstrap needs at least one task, each with at least one value")
    rng = random.Random(seed)
    idx = range(len(clusters))
    draws = [stat([clusters[i] for i in rng.choices(idx, k=len(clusters))]) for _ in range(b)]
    return quantile(draws, 0.025), quantile(draws, 0.975)


def paired_delta(
    a: Mapping[str, Sequence[float]], b: Mapping[str, Sequence[float]], seed: int = 0
) -> tuple[float, tuple[float, float]]:
    """Mean per-task difference a - b on the task intersection, with a task-clustered bootstrap CI."""
    common = sorted(set(a) & set(b))
    diffs = {t: [statistics.fmean(a[t]) - statistics.fmean(b[t])] for t in common if a[t] and b[t]}
    if not diffs:
        raise ValueError("paired_delta needs at least one task with values on both sides")
    delta = statistics.fmean(d[0] for d in diffs.values())
    return delta, cluster_bootstrap(diffs, lambda cs: statistics.fmean(c[0] for c in cs), seed=seed)
