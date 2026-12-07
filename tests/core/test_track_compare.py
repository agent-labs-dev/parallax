"""`parallax compare` refuses a pair through `rows.identity_conflicts`, the one identity rule.

The run records are built from the real projection, so the metadata round-trips the way Langfuse
returns it: one string per key, list values JSON-encoded.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from parallax.cli import FAILED, main
from parallax.models import TrialResult
from parallax.stats import MixedJudgeIdentities
from parallax.track import sink
from parallax.track.compare import VERIFIED, RunRecord, TaskRecord, compare_rows, identity_of
from parallax.track.projection import project
from parallax.track.rows import LoadedRun, identity_conflicts, load_run

R1 = Path(__file__).parent / "fixtures" / "runs" / "r1"
ROW = "alpha|m1"


def _tracked(*, head: str | None = "px1", policy: str = "p1", judge: tuple[str, ...] = (), trial=None) -> RunRecord:
    loaded = load_run(R1)
    loaded = LoadedRun(
        path=loaded.path,
        manifest=loaded.manifest.model_copy(update={"grading_policy": policy, "judge": judge}),
        results=tuple(trial(r) if trial else r for r in loaded.results),
    )
    spec = next(run for run in project(loaded, parallax_head=head).runs if run.row == ROW)
    metadata = {k: v if isinstance(v, str) else json.dumps(v) for k, v in spec.metadata.items()}
    tasks = {
        f"{r.task_id}@v{r.task_version}": TaskRecord(r.task_id, r.task_version, (), None, None)
        for r in loaded.results
        if r.harness == "alpha"
    }
    return RunRecord(spec.name, spec.name, datetime(2026, 10, 1, tzinfo=UTC), metadata, {}, tasks)


def _alpha(update: dict[str, object]):
    def rewrite(r: TrialResult) -> TrialResult:
        return r.model_copy(update=update) if r.harness == "alpha" else r

    return rewrite


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"trial": _alpha({"task_version": 2})}, "differs (v1 -> v2)"),
        ({"policy": "p2"}, "grading policy differs"),
        ({"judge": ("other/judge",)}, "judge differs"),
        ({"trial": _alpha({"harness_version": "2.0"})}, f"harness version of {ROW} differs"),
        ({"trial": _alpha({"config_hash": "cfg2"})}, f"harness config of {ROW} differs"),
        ({"head": "px2"}, "parallax head differs"),
        ({"head": None}, "parallax head differs (px1 -> unrecorded)"),
        ({"trial": _alpha({"judge_identity": "browser-evidence-v2:abc"})}, "judging identity differs (none ->"),
    ],
)
def test_a_tracked_pair_refuses_for_the_same_reasons_as_a_run_dir_pair(changes: dict[str, object], reason: str) -> None:
    conflicts = identity_conflicts(identity_of(_tracked()), identity_of(_tracked(**changes)))
    assert conflicts and all(reason in c for c in conflicts), conflicts


def test_a_tracked_pair_that_measured_the_same_thing_pairs() -> None:
    # The served models are the treatment: a candidate that served another model still pairs.
    served = _alpha({"actual_models": ("m2",)})
    assert identity_conflicts(identity_of(_tracked()), identity_of(_tracked(trial=served))) == ()


def test_a_config_treatment_pairs_a_config_change_and_refuses_any_other() -> None:
    base = identity_of(_tracked())
    arm = identity_of(_tracked(trial=_alpha({"config_hash": "cfg2"})))
    assert identity_conflicts(base, arm, config_is_treatment=True) == ()
    moved = identity_of(_tracked(head="px2", trial=_alpha({"config_hash": "cfg2"})))
    conflicts = identity_conflicts(base, moved, config_is_treatment=True)
    assert conflicts and all("parallax head differs" in c for c in conflicts), conflicts


def test_runs_graded_under_different_judging_identities_are_never_compared() -> None:
    # No flag overrides this: the two sides' verdicts answer different questions.
    regraded = _tracked(trial=_alpha({"judge_identity": "browser-evidence-v2:abc"}))
    with pytest.raises(MixedJudgeIdentities, match="different judging identities"):
        compare_rows(_tracked(), regraded)


def test_compare_verdict_file_distinguishes_an_incompatible_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scores = {VERIFIED: 1.0, "valid_trials": 1.0, "invalid_trials": 0.0}
    base = replace(_tracked(), id="baseline", name="baseline", scores=scores)
    candidate = replace(
        _tracked(trial=_alpha({"config_hash": "cfg2"})), id="candidate", name="candidate", scores=scores
    )
    monkeypatch.setattr(sink, "connect", lambda *, write: (None, sink.Project("test", "test", "https://example.com")))
    monkeypatch.setattr(sink, "list_runs", lambda *_: sink.Listing((candidate, base)))
    monkeypatch.setattr(sink, "load_tasks", lambda _, run: run)

    verdict = tmp_path / "verdict.json"
    assert (
        main(["compare", "candidate", "--baseline", "baseline", "--fail-on-regression", "--verdict-file", str(verdict)])
        == FAILED
    )
    assert json.loads(verdict.read_text()) == {"compared": 0, "uncompared": 1, "regressed": 0}
    assert f"harness config of {ROW} differs" in capsys.readouterr().out
