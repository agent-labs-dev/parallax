import json
from pathlib import Path

import pytest
from parallax.models import Verdict
from parallax.track.compare import VERIFIED, RunRecord
from parallax.track.paired import local_report, paired_report
from parallax.track.projection import ItemInput, ItemOutput, project
from parallax.track.rows import load_run

RUN = Path(__file__).parent / "fixtures/runs/r1"


def test_local_report(tmp_path: Path) -> None:
    report = local_report(RUN, "alpha|m1", "beta")
    assert "Local run r1 (unverified)" in report
    assert "paired 7/8" in report and "delta withheld" in report
    with pytest.raises(ValueError, match="product experiment"):
        local_report(RUN, "alpha", "oracle")
    with pytest.raises(ValueError, match="expected one experiment"):
        local_report(RUN, "alpha", "absent")
    loaded = load_run(RUN)
    (tmp_path / "manifest.json").write_text(loaded.manifest.model_dump_json())
    with pytest.raises(ValueError, match="trial journal"):
        local_report(tmp_path, "alpha", "beta")
    (tmp_path / "results.jsonl").write_text(
        "\n".join(r.model_dump_json() for r in loaded.results if r.task_id != "saas-a")
    )
    with pytest.raises(ValueError, match="missing task"):
        local_report(tmp_path, "alpha", "beta")


def _row(name: str) -> tuple[RunRecord, list[tuple[ItemInput, ItemOutput]]]:
    tracked = project(load_run(RUN))
    spec = next(run for run in tracked.runs if run.harness == name)
    meta = {k: v if isinstance(v, str) else json.dumps(v) for k, v in spec.metadata.items()}
    run = RunRecord(spec.name, spec.name, tracked.created_at, meta, {VERIFIED: 1}, {})
    return run, [(trace.input, trace.output) for trace in spec.traces]


def test_report_uses_repeat_receipts_including_invalid_and_missing() -> None:
    left, a = _row("alpha")
    right, b = _row("beta")
    report = paired_report(left, right, a, b)
    assert "paired 7/8" in report and "invalid 1" in report and "delta withheld" in report
    assert "cost source metered" in report and "actual models m1" in report
    b[0][1].repeats[0].verdict = Verdict.FAIL
    report = paired_report(left, right, a, b)
    assert "alpha|m1 minus beta|m1" in report and "paired 8/8" in report
    assert "Pass@1 delta -37.5%" in report and "95% CI" in report
    for items in (a, b):
        items[0][1].repeats.pop()
    report = paired_report(left, right, a, b)
    assert report.count("missing 1") == 2 and "delta withheld" in report
    with pytest.raises(ValueError, match="missing task"):
        paired_report(left, right, a[1:], b[1:])


@pytest.mark.parametrize(
    "field", ["run_id", "judge_policy", "judge", "judge_identity", "judge_stop", "repeats", "planned_task_sha256"]
)
def test_metadata_drift(field: str) -> None:
    left, a = _row("alpha")
    right, b = _row("beta")
    right.metadata[field] = "other"
    with pytest.raises(ValueError, match=field.replace("judge_stop", "judge stop")):
        paired_report(left, right, a, b)


def test_item_drift() -> None:
    left, a = _row("alpha")
    right, b = _row("beta")
    item, output = b[0]
    output.repeats[0].task_sha256 = "other"
    with pytest.raises(ValueError, match="changed hash"):
        paired_report(left, right, a, b)
    output.repeats[0].config_hash = "other"
    with pytest.raises(ValueError, match="config drift"):
        paired_report(left, right, a, b)
    item.task_version += 1
    with pytest.raises(ValueError, match="task version"):
        paired_report(left, right, a, b)


def test_pair_command_requires_two_verified_products(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from types import SimpleNamespace

    from parallax import cli
    from parallax.track import sink

    left, a = _row("alpha")
    right, b = _row("beta")
    rows = [left, right]
    data = {left.id: a, right.id: b}
    monkeypatch.setattr(sink, "connect", lambda write: (None, None))
    monkeypatch.setattr(sink, "list_runs", lambda client, dataset: sink.Listing(tuple(rows)))
    monkeypatch.setattr(
        sink,
        "experiment_items",
        lambda client, id_, fields: [
            SimpleNamespace(input=i.model_dump(mode="json"), output=o.model_dump(mode="json")) for i, o in data[id_]
        ],
    )
    with monkeypatch.context() as patch:
        patch.setattr(sink, "connect", lambda **kwargs: pytest.fail("unexpected tracking connection"))
        assert cli.main(["pair", "--local", str(RUN), "alpha", "beta"]) == cli.OK
        assert "unverified" in capsys.readouterr().out
    argv = ["pair", "r1", "alpha", "beta"]
    left.scores.clear()
    assert cli.main(argv) == cli.USAGE
    for row in rows:
        row.scores[VERIFIED] = 1
    assert cli.main(argv) == cli.OK
    assert "paired 7/8" in capsys.readouterr().out
    assert cli.main(["pair", "r1", "alpha|m1", "beta|m1"]) == cli.OK
    rows.append(right)
    assert cli.main(argv) == cli.USAGE


def test_sparse_plans_use_only_the_models_planned_tasks() -> None:
    from dataclasses import replace

    from parallax.track.projection import planned_task_sha256

    loaded = load_run(RUN)
    task, digest = loaded.manifest.tasks[0]
    manifest = loaded.manifest.model_copy(update={"tasks_by_model": {"m1": (task,)}})
    subset = tuple(r for r in loaded.results if r.task_id == task and r.model == "m1")
    projected = project(replace(loaded, manifest=manifest, results=subset))
    assert {r.metadata["planned_task_sha256"] for r in projected.runs} == {planned_task_sha256([(task, digest)])}
