"""CLI exit codes, the Langfuse preflight, and the workflow `parallax ci init` writes."""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from parallax import cli, provenance, runner
from parallax.cli import ENVIRONMENT, FAILED, OK, USAGE, main
from parallax.track import sink, upload
from parallax.track.compare import RunRecord

TASKS = str(Path(__file__).parent / "fixtures" / "tasks")
RUN = ["run", TASKS, "--harness", "oracle", "--isolation", "host"]


def write_manifest(out: Path, judge_stopped: bool = False) -> None:
    fixture = Path(__file__).parent / "fixtures" / "runs" / "r1" / "manifest.json"
    manifest = json.loads(fixture.read_text())
    if judge_stopped:
        manifest["judge_stop"] = {"reason": "HTTP 403: Key limit exceeded (daily limit)", "unstarted_trials": 2}
    (out / "manifest.json").write_text(json.dumps(manifest))


def _tracked(name: str, run_id: str, row: str = "h|m", branch: str = "main") -> RunRecord:
    return RunRecord(
        name,
        f"{run_id}-{row}",
        datetime(2026, 11, 1, tzinfo=UTC),
        {"run_id": run_id, "row": row, "branch": branch},
        {},
        {},
    )


def test_baseline_accepts_a_run_reference_beside_metadata_filters() -> None:
    run = _tracked("gh-42050950143-1", "gh-42050950143-1")
    where, named = cli.baseline_args(["branch=main", "gh-42050950143-1", "note=x=y"], [run])
    assert where == {"branch": "main", "note": "x=y"}
    assert named == [run]


def test_baseline_prefers_an_exact_run_reference_over_metadata_with_an_equals_sign() -> None:
    run = _tracked("release=old", "release=old")
    where, named = cli.baseline_args(["release=old"], [run])
    assert where == {}
    assert named == [run]


def test_a_submitted_run_id_selects_its_run_in_compare_and_show() -> None:
    run = _tracked("2026-11-01 00:00 agent/m 7f3c", "cm-main-2045")
    where, named = cli.baseline_args(["cm-main-2045"], [run])
    assert (where, named) == ({}, [run])
    assert sink.find_runs([run], "cm-main-2045") == [run]


def test_run_passes_the_submitted_run_id_to_the_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chosen: list[str | None] = []
    write_manifest(tmp_path)
    monkeypatch.setattr(sink, "connect", lambda write: (None, None))
    monkeypatch.setattr(runner, "run", lambda tasks, harnesses, models, opts: chosen.append(opts.run_id) or tmp_path)
    monkeypatch.setattr(runner, "latest_results", lambda *args: [])
    monkeypatch.setattr(upload, "seal", lambda run_dir, *, dataset, note, meta: None)
    monkeypatch.setattr(cli, "upload_one", lambda run_dir: OK)
    assert main([*RUN, "--run-id", "cm-main-2045"]) == OK
    assert chosen == ["cm-main-2045"]


def interrupted_run(run: Path) -> None:
    """r1's finished trials plus the directory of one trial cancelled before it wrote a row."""
    shutil.copytree(Path(__file__).parent / "fixtures" / "runs" / "r1", run, dirs_exist_ok=True)
    (run / "provenance.json").write_text(
        provenance.Provenance(parallax_head="head", task_hashes={}, judge_policy="test").model_dump_json()
    )
    (run / "trials" / "cancelled").mkdir(parents=True)
    (run / "trials" / "cancelled" / "trajectory.json").write_text("{}")


def stop_at_deadline(run: Path, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Interrupt the run, with Langfuse faked at its push; returns what the upload held."""
    held: list[Path] = []
    project = sink.Project("project", "test", "https://example.test")

    def push(
        client: object, project_: object, tracked: object, evidence: upload.Evidence
    ) -> tuple[tuple[str, str, str], ...]:
        held.extend(Path(n) for z in evidence.zips.values() for n in zipfile.ZipFile(io.BytesIO(z)).namelist())
        return (("experiment", "id", "https://example.test/run"),)

    def deadline(*args: object) -> Path:
        interrupted_run(run)
        raise KeyboardInterrupt

    monkeypatch.setattr(sink, "connect", lambda write: (None, None))
    monkeypatch.setattr(runner, "run", deadline)
    monkeypatch.setattr(upload, "connect", lambda write: (None, project))
    monkeypatch.setattr(upload, "push", push)
    monkeypatch.setattr(upload, "mismatches", lambda *args: [])
    monkeypatch.setattr(upload, "mark_verified", lambda *args: pytest.fail("a partial run was marked verified"))
    return held


def test_a_run_stopped_at_its_deadline_uploads_its_finished_trials_and_stays_resumable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "run"
    run.mkdir()
    held = stop_at_deadline(run, monkeypatch)
    assert main([*RUN, "--out", str(run)]) == 130
    assert any(p.parts[0] == "trials" for p in held) and not any("cancelled" in p.parts for p in held)
    assert not (run / upload.SEAL).exists() and not (tmp_path / "run.verified.json").exists()
    assert (run / "trials" / "cancelled").is_dir() and not list(tmp_path.glob(".run.*"))


@pytest.mark.parametrize("failure", [upload.TrackError("changed"), ValueError("bad manifest"), OSError("disk")])
def test_an_upload_that_fails_at_the_deadline_never_replaces_the_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    run = tmp_path / "run"
    run.mkdir()
    stop_at_deadline(run, monkeypatch)

    def refuse(*args: object, **kwargs: object) -> None:
        raise failure

    monkeypatch.setattr(upload, "upload_finished", refuse)
    assert main([*RUN, "--out", str(run)]) == 130
    assert not (run / upload.SEAL).exists()


def test_a_run_stopped_before_any_trial_finished_uploads_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def deadline(*args: object) -> Path:
        raise KeyboardInterrupt

    monkeypatch.setattr(sink, "connect", lambda write: (None, None))
    monkeypatch.setattr(runner, "run", deadline)
    monkeypatch.setattr(upload, "seal", lambda *args, **kw: pytest.fail("sealed an empty run"))
    assert main([*RUN, "--out", str(tmp_path)]) == 130


def test_baseline_rejects_a_reference_to_no_tracked_run() -> None:
    with pytest.raises(cli.UsageError, match="matched no run"):
        cli.baseline_args(["gh-missing"], [])


@pytest.mark.parametrize("value", ["branch=", "=main"])
def test_baseline_rejects_an_empty_metadata_key_or_value(value: str) -> None:
    with pytest.raises(cli.UsageError):
        cli.baseline_args([value], [])


def test_a_run_without_langfuse_stops_before_executing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LANGFUSE_BASE_URL", "LANGFUSE_HOST", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(runner, "run", lambda *args: pytest.fail("execution started without Langfuse"))
    assert main([*RUN, "--out", str(tmp_path / "run")]) == ENVIRONMENT


def test_compare_with_keys_but_no_server_names_only_the_missing_setting(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
    monkeypatch.delenv("LANGFUSE_HOST", raising=False)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "test-public")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "test-secret")

    assert main(["compare", "candidate", "--baseline", "baseline"]) == ENVIRONMENT
    error = capsys.readouterr().err
    assert "LANGFUSE_BASE_URL (or LANGFUSE_HOST)" in error
    assert "project's configuration" in error
    assert "LANGFUSE_PUBLIC_KEY" not in error
    assert "LANGFUSE_SECRET_KEY" not in error


@pytest.mark.parametrize("judge_stopped", [False, True])
@pytest.mark.parametrize(("uploaded", "want"), [(OK, FAILED), (ENVIRONMENT, ENVIRONMENT)])
def test_an_invalid_run_is_sealed_uploaded_and_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, uploaded: int, want: int, judge_stopped: bool
) -> None:
    sealed: list[dict[str, str]] = []
    write_manifest(tmp_path, judge_stopped)
    monkeypatch.setattr(sink, "connect", lambda write: (None, None))
    monkeypatch.setattr(runner, "run", lambda *args: tmp_path)
    monkeypatch.setattr(runner, "latest_results", lambda *args: [])
    monkeypatch.setattr(runner, "invalid_share", lambda *args: 0.1 if judge_stopped else 1.0)
    monkeypatch.setattr(upload, "seal", lambda run_dir, *, dataset, note, meta: sealed.append(meta))
    monkeypatch.setattr(cli, "upload_one", lambda run_dir: uploaded)
    assert main([*RUN, "--meta", "branch=main"]) == want
    assert sealed == [{"branch": "main"}]


def test_nothing_pending_is_not_an_error(tmp_path: Path) -> None:
    assert main(["upload", "--resume", "--root", str(tmp_path)]) == OK


@pytest.mark.parametrize(
    "argv",
    [
        ["check", "no-such-task", "--tasks", TASKS, "--lint-only"],
        [*RUN, "--world-port", "17801"],
        [*RUN, "--run-id", ""],
        [*RUN, "--run-id", "x" * 201],
        [*RUN, "--provenance", "no-equals-sign"],
        *([*RUN, "--pair", pair, "--dry-run"] for pair in ("mini-repo", "=m/x", "mini-repo=")),
        *(["ci", "init", "--suite", "core", "--harness", "oracle", "--runner", r] for r in ("a: b", "a'b")),
        ["ci", "init", "--suite", "core", "--harness", "oracle", "--upstream", "gemini"],
        ["ci", "init", "--suite", "core", "--harness", "oracle", "--report-sink", "slack"],
    ],
)
def test_bad_invocations_are_usage_errors(argv: list[str]) -> None:
    assert main(argv) == USAGE


def test_resume_of_a_non_run_is_a_usage_error(tmp_path: Path) -> None:
    assert main([*RUN, "--resume", str(tmp_path)]) == USAGE


def test_check_reports_unjudged_controls(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check", TASKS, "--isolation", "host"]) == FAILED
    assert "0/3 tasks pass their controls" in capsys.readouterr().out


def test_show_says_which_experiments_it_skipped(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    listing = sink.Listing((), 2, ("run_id", "row"))
    monkeypatch.setattr(sink, "connect", lambda write: (None, None))
    monkeypatch.setattr(sink, "list_runs", lambda client, dataset: listing)
    assert main(["show"]) == OK
    assert capsys.readouterr().out.strip() == (
        "2 experiments on this dataset lack Parallax run metadata (run_id, row); they were skipped"
    )


def test_compare_names_the_metadata_a_skipped_experiment_lacks(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    listing = sink.Listing((), 6, ("run_id", "judge_policy"))
    monkeypatch.setattr(sink, "connect", lambda write: (None, None))
    monkeypatch.setattr(sink, "list_runs", lambda client, dataset: listing)
    assert main(["compare"]) == ENVIRONMENT
    err = capsys.readouterr().err
    assert "nothing to compare: 6 experiments on this dataset lack Parallax run metadata" in err
    assert "nothing is recorded yet" not in err


def test_compare_still_says_nothing_is_recorded_for_an_empty_dataset(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sink, "connect", lambda write: (None, None))
    monkeypatch.setattr(sink, "list_runs", lambda client, dataset: sink.Listing(()))
    assert main(["compare"]) == ENVIRONMENT
    assert "nothing is recorded yet" in capsys.readouterr().err


def test_ci_init_writes_a_workflow_that_runs_compares_and_comments(tmp_path: Path) -> None:
    path = tmp_path / "parallax.yml"
    argv = ["ci", "init", "--suite", "core", "--harness", "hermes", "--model", "openai/gpt-5", "--path", str(path)]
    install = 'echo "step: one" && pip install hermes-agent  # pinned\nnpm i -g other'
    assert main([*argv, "--install", install]) == OK
    workflow = yaml.safe_load(path.read_text())
    job = workflow["jobs"]["evaluate"]
    assert job["if"].startswith("vars.PARALLAX_LANGFUSE_PROJECT != ''") and "head.repo.fork" in job["if"]
    # A push or pull request runs only once the repository sets a campaign budget.
    assert "vars.PARALLAX_BUDGET_USD != ''" in job["if"] and "vars.PARALLAX_RESERVE_USD != ''" in job["if"]
    assert {"budget", "reserve"} <= {
        k for k, v in workflow[True]["workflow_dispatch"]["inputs"].items() if v.get("required")
    }
    # Without a judge panel every question is undecided, which makes the trial INVALID.
    assert {
        "PARALLAX_JUDGE_MODELS",
        "PARALLAX_JUDGE_BASE_URL",
        "PARALLAX_JUDGE_API_KEY",
        "PARALLAX_JUDGE_PROVIDERS",
    } <= job["env"].keys()
    # Both metered wires and both extra report sinks are written unless the options narrow them.
    assert {"PARALLAX_UPSTREAM_OPENAI_KEY", "PARALLAX_UPSTREAM_ANTHROPIC_KEY"} <= job["env"].keys()
    assert job["env"]["PARALLAX_UPSTREAM_ANTHROPIC"] == "${{ vars.PARALLAX_UPSTREAM_ANTHROPIC }}"
    steps = {step.get("name"): step for step in job["steps"]}
    assert {"Post to the results issue", "Send the report to a webhook"} <= steps.keys()
    assert "inputs.runner" in job["runs-on"] and "github.run_id" in workflow["concurrency"]["group"]
    assert steps["Install the harness"]["run"] == install + "\n"
    assert steps["Finish an interrupted upload"]["if"] == "failure()"
    comment = steps["Compare with main"]["run"]
    assert 'compare "$RUN_ID" --baseline "branch=main"' in comment and "gh pr comment" in comment
    assert "--edit-last" not in comment  # it would edit another workflow's newer comment
    assert main(argv) == USAGE  # an existing workflow is kept unless --force
    assert main([*argv, "--force"]) == OK


def test_ci_init_runs_no_draft_and_waits_for_the_queue_label_when_given_one(tmp_path: Path) -> None:
    path = tmp_path / "parallax.yml"
    argv = ["ci", "init", "--suite", "core", "--harness", "hermes", "--path", str(path)]
    assert main(argv) == OK
    plain = yaml.safe_load(path.read_text())
    assert "labeled" not in plain[True]["pull_request"]["types"] and "draft" in plain["jobs"]["evaluate"]["if"]
    assert main([*argv, "--queue-label", "queue", "--force"]) == OK
    queued = yaml.safe_load(path.read_text())
    assert "labeled" in queued[True]["pull_request"]["types"]
    assert "labels.*.name, 'queue'" in queued["jobs"]["evaluate"]["if"]
    assert "-label" in queued["concurrency"]["group"]


@pytest.mark.parametrize("wire", ["openai", "anthropic"])
def test_ci_init_names_only_the_upstream_wire_it_is_given(tmp_path: Path, wire: str) -> None:
    path = tmp_path / "parallax.yml"
    argv = ["ci", "init", "--suite", "lite", "--harness", "hermes", "--model", "openai/gpt-5"]
    assert main([*argv, "--upstream", wire, "--report-sink", "issue", "--path", str(path)]) == OK
    workflow = yaml.safe_load(path.read_text())
    job = workflow["jobs"]["evaluate"]
    text = path.read_text()
    other = "ANTHROPIC" if wire == "openai" else "OPENAI"
    assert f"PARALLAX_UPSTREAM_{wire.upper()}_KEY" in job["env"]
    assert f"PARALLAX_UPSTREAM_{other}_KEY" not in text
    names = {step.get("name") for step in job["steps"]}
    assert "Post to the results issue" in names and "Send the report to a webhook" not in names
    assert "PARALLAX_REPORT_WEBHOOK" not in text
    assert job["permissions"]["issues"] == "write"


def test_ci_init_writes_no_provider_key_or_report_sink_when_given_none(tmp_path: Path) -> None:
    path = tmp_path / "parallax.yml"
    argv = ["ci", "init", "--suite", "conformance", "--harness", "oracle"]
    assert main([*argv, "--upstream", "", "--report-sink", "", "--path", str(path)]) == OK
    workflow = yaml.safe_load(path.read_text())
    job = workflow["jobs"]["evaluate"]
    text = path.read_text()
    assert not [key for key in job["env"] if key.startswith("PARALLAX_UPSTREAM_")]
    assert "PARALLAX_UPSTREAM_" not in text and "PARALLAX_REPORT_WEBHOOK" not in text
    names = {step.get("name") for step in job["steps"]}
    assert "Post to the results issue" not in names and "Send the report to a webhook" not in names
    assert "issues" not in job["permissions"]


def evaluate(script: str, tmp_path: Path, **env: str) -> list[str]:
    """The Evaluate step as the runner executes it, with `parallax` replaced by a stub that prints its argv."""
    stub = tmp_path / "parallax"
    stub.write_text('#!/bin/sh\nfor a in "$@"; do echo "$a"; done\n')
    stub.chmod(0o755)
    base = {
        "PATH": os.environ["PATH"],
        "PARALLAX": str(stub),
        "BRANCH": "main",
        "RUN_ID": "gh-1-1",
        "GITHUB_SHA": "a" * 40,
    }
    done = subprocess.run(
        ["bash", "-e", "-c", script], env=base | env, cwd=tmp_path, capture_output=True, text=True, check=True
    )
    return done.stdout.splitlines()


def test_a_dispatch_overrides_the_defaults_and_records_no_baseline(tmp_path: Path) -> None:
    path = tmp_path / "parallax.yml"
    argv = ["ci", "init", "--suite", "core conf-*", "--harness", "oracle", "--repeats", "2", "--path", str(path)]
    assert main(argv) == OK
    (tmp_path / "conf-x").touch()  # a glob the shell must not expand
    script = next(
        s["run"] for s in yaml.safe_load(path.read_text())["jobs"]["evaluate"]["steps"] if s.get("name") == "Evaluate"
    )
    push = evaluate(
        script, tmp_path, GITHUB_EVENT_NAME="push", SUITE="", HARNESS="", MODEL="", BUDGET="5", RESERVE="0.5"
    )
    assert push[push.index("--budget") + 1] == "5" and push[push.index("--reserve") + 1] == "0.5"
    with pytest.raises(subprocess.CalledProcessError, match="returned non-zero"):
        evaluate(script, tmp_path, GITHUB_EVENT_NAME="push", SUITE="", HARNESS="", MODEL="", BUDGET="", RESERVE="0.5")
    assert push[:6] == ["run", "core", "conf-*", "--harness", "oracle", "--repeats"] and "branch=main" in push
    assert "--model" not in push and push[push.index("--note") + 1] == "main aaaaaaaa"
    assert push[push.index("--run-id") + 1] == "gh-1-1"  # the id the Report and Compare steps select the run by
    dispatch = evaluate(
        script, tmp_path, GITHUB_EVENT_NAME="workflow_dispatch", SUITE="lite", HARNESS="hermes", MODEL="openai/gpt-5-mini",
        REPEATS="1", CONCURRENCY="8", NOTE="scale run B", BUDGET="20", RESERVE="1",
    )  # fmt: skip
    assert dispatch[:6] == ["run", "lite", "--harness", "hermes", "--model", "openai/gpt-5-mini"]
    assert (
        dispatch[dispatch.index("--concurrency") + 1] == "8" and dispatch[dispatch.index("--note") + 1] == "scale run B"
    )
    assert "branch=main" not in dispatch  # a campaign never becomes the branch's baseline


def _zip_of(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return buffer.getvalue()


def _evidence_run(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from parallax.track.sink import EVIDENCE

    items = [
        SimpleNamespace(
            input=json.dumps({"task_id": task, "task_version": 1}),
            output=json.dumps({EVIDENCE: f"ref-{task}"}),
        )
        for task in ("alpha", "beta")
    ]
    run = _tracked("exp", "gh-1", row="agent|fast")
    zips = {"ref-alpha": _zip_of({"results.jsonl": "{}\n", "trial/trajectory.json": "alpha"}), "ref-beta": _zip_of({})}
    monkeypatch.setattr(sink, "connect", lambda write: (None, None))
    monkeypatch.setattr(sink, "list_runs", lambda client, dataset: sink.Listing((run,)))
    monkeypatch.setattr(sink, "experiment_items", lambda client, experiment_id, fields: iter(items))
    monkeypatch.setattr(sink, "media_bytes", lambda client, reference: zips.get(reference))


def test_show_unpacks_a_tasks_uploaded_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _evidence_run(monkeypatch)
    assert main(["show", "gh-1", "--evidence", str(tmp_path), "--task", "alpha"]) == OK
    task_dir = tmp_path / "agent-fast" / "alpha@v1"
    assert (task_dir / "trial" / "trajectory.json").read_text() == "alpha"
    assert capsys.readouterr().out.strip() == str(task_dir)
    assert not (tmp_path / "agent-fast" / "beta@v1").exists()


def test_show_evidence_refuses_a_directory_that_already_holds_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _evidence_run(monkeypatch)
    assert main(["show", "gh-1", "--evidence", str(tmp_path), "--task", "alpha"]) == OK
    assert main(["show", "gh-1", "--evidence", str(tmp_path), "--task", "alpha"]) == ENVIRONMENT


def test_show_evidence_unpacks_from_every_row_that_has_the_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from types import SimpleNamespace

    from parallax.track.sink import EVIDENCE

    def item(task: str) -> SimpleNamespace:
        return SimpleNamespace(
            input=json.dumps({"task_id": task, "task_version": 1}), output=json.dumps({EVIDENCE: "ref"})
        )

    fast, slow = _tracked("gh-1", "gh-1", row="agent|fast"), _tracked("gh-1", "gh-1", row="agent|slow")
    by_run = {fast.id: [item("alpha")], slow.id: [item("beta")]}
    monkeypatch.setattr(sink, "connect", lambda write: (None, None))
    monkeypatch.setattr(sink, "list_runs", lambda client, dataset: sink.Listing((fast, slow)))
    monkeypatch.setattr(sink, "experiment_items", lambda client, experiment_id, fields: iter(by_run[experiment_id]))
    monkeypatch.setattr(sink, "media_bytes", lambda client, reference: _zip_of({"trial/trajectory.json": "x"}))
    assert main(["show", "gh-1", "--evidence", str(tmp_path), "--task", "beta"]) == OK
    assert (tmp_path / "agent-slow" / "beta@v1" / "trial" / "trajectory.json").exists()
    assert not (tmp_path / "agent-fast").exists()


@pytest.mark.parametrize("task_id", ["../../escape", "/abs/escape", "../../../escape"])
def test_show_evidence_refuses_a_task_id_that_resolves_outside_the_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], task_id: str
) -> None:
    from types import SimpleNamespace

    from parallax.track.sink import EVIDENCE

    item = SimpleNamespace(
        input=json.dumps({"task_id": task_id, "task_version": 1}), output=json.dumps({EVIDENCE: "ref"})
    )
    run = _tracked("exp", "gh-1", row="agent|fast")
    monkeypatch.setattr(sink, "connect", lambda write: (None, None))
    monkeypatch.setattr(sink, "list_runs", lambda client, dataset: sink.Listing((run,)))
    monkeypatch.setattr(sink, "experiment_items", lambda client, experiment_id, fields: iter([item]))
    monkeypatch.setattr(sink, "media_bytes", lambda client, reference: _zip_of({"x.txt": "x"}))
    out = tmp_path / "out"
    assert main(["show", "gh-1", "--evidence", str(out)]) == ENVIRONMENT
    assert "resolves outside" in capsys.readouterr().err
    assert not any(p.name == "x.txt" for p in tmp_path.rglob("*"))


def test_show_evidence_names_a_task_the_run_lacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _evidence_run(monkeypatch)
    assert main(["show", "gh-1", "--evidence", str(tmp_path), "--task", "gamma"]) == ENVIRONMENT
    assert "no task 'gamma'" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [["show", "--evidence", "out"], ["show", "gh-1", "--task", "alpha"]])
def test_show_evidence_flags_need_each_other(argv: list[str]) -> None:
    assert main(argv) == USAGE


def test_regrade_summary_counts_retried_trial_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from parallax import regrade

    write_manifest(tmp_path)
    out = tmp_path / "copy"
    out.mkdir()
    fixture = Path(__file__).parent / "fixtures" / "runs" / "r1" / "results.jsonl"
    row = json.loads(fixture.read_text().splitlines()[0])
    (out / "results.jsonl").write_text(
        json.dumps(dict(row, verdict="invalid")) + "\n" + json.dumps(dict(row, verdict="pass", attempt=1)) + "\n"
    )

    async def replay(*args: object) -> regrade.Regraded:
        return regrade.Regraded(out=out, regraded=1, kept=1, judge_cost_usd=0)

    monkeypatch.setattr(regrade, "regrade", replay)
    monkeypatch.setattr(cli, "tasks_for", lambda *_: [])
    assert main(["regrade", str(tmp_path), "--out", str(out)]) == OK
    assert "pass=1" in capsys.readouterr().out.splitlines()


def test_registry_isolates_a_broken_plugin(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from parallax.harnesses import base

    load = base.load_harness

    def plugin(name: str) -> object:
        if name == "bad":
            raise RuntimeError("private configuration")
        return load(name)

    monkeypatch.setattr(base, "load_harness", plugin)
    monkeypatch.setattr(base, "known_names", lambda: {"bad", "hermes"})
    assert main(["harnesses"]) == OK
    output = capsys.readouterr().out
    assert "private configuration" not in output
    assert "bad  unavailable" in output and "hermes  open" in output
    assert main(["doctor", "bad"]) == ENVIRONMENT
    assert main(["doctor", "missing"]) == USAGE
    assert main(["doctor", ""]) == USAGE


def test_doctor_checks_effective_clock_offline(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["doctor", "hermes"]) == OK
    assert "eligible with docker isolation" in capsys.readouterr().out
    assert main(["doctor", "hermes", "versus", "--isolation", "remote"]) == OK
    report = capsys.readouterr().out
    assert "eligible with remote isolation" in report and "requires world_clock" in report
