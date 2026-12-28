"""Statistics: estimators checked against hand-computed values."""

from __future__ import annotations

import statistics

import pytest
from parallax.stats import cluster_bootstrap, paired_delta


def mean(clusters) -> float:
    return statistics.fmean(statistics.fmean(c) for c in clusters)


def test_cluster_bootstrap_is_deterministic_under_a_seed_and_brackets_the_estimate() -> None:
    per_task = {"a": [1.0, 1.0, 0.0], "b": [0.0, 0.0, 0.0], "c": [1.0, 0.0, 1.0], "d": [1.0, 1.0, 1.0]}
    first = cluster_bootstrap(per_task, mean, b=2_000, seed=0)
    assert first == cluster_bootstrap(per_task, mean, b=2_000, seed=0)
    assert first[0] <= mean(list(per_task.values())) <= first[1]


def test_paired_delta_weighs_each_task_the_same_whatever_its_repeats() -> None:
    a = {"one": [1.0], "many": [1.0, 0.0, 0.0, 0.0]}
    b = {"one": [0.0], "many": [1.0, 0.0, 0.0, 0.0]}
    delta, (low, high) = paired_delta(a, b)
    assert delta == pytest.approx(0.5) and low <= delta <= high
