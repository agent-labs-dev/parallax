"""`parallax` command line: run, show, compare, upload --resume, watch, check and ci init.

Exit codes: 0 ok; 1 a failed check, a run with INVALID > 10%, or a regression under
--fail-on-regression; 2 usage error; 3 environment (docker, world boot, or Langfuse).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from parallax import __version__
from parallax.box import BoxError
from parallax.harnesses.base import HarnessError, load_harness
from parallax.judge import JudgeConfigError
from parallax.models import Isolation, Task, TrialResult, Verdict
from parallax.task import SelectError, TaskError, discover, lint, lint_suites, rebind_persona, resolve, suite_roots
from parallax.track.projection import DEFAULT_DATASET
from parallax.track.sink import LANGFUSE_ERRORS, TrackError

if TYPE_CHECKING:
    from langfuse import Langfuse

    from parallax.track.compare import RunRecord

OK, FAILED, USAGE, ENVIRONMENT = 0, 1, 2, 3
RUNS = Path("runs")
logger = logging.getLogger("parallax")


class UsageError(Exception):
    """A bad invocation: exit 2 with the message."""


def csv(value: str) -> tuple[str, ...]:
    return tuple(v.strip() for v in value.split(",") if v.strip())


def pairs(values: Sequence[str], flag: str) -> list[tuple[str, str]]:
    """`KEY=VALUE` arguments; the value may hold `=`, the key never does."""
    out: list[tuple[str, str]] = []
    for value in values:
        key, sep, rest = value.partition("=")
        if not (sep and key and rest):
            raise UsageError(f"{flag} takes KEY=VALUE, got {value!r}")
        out.append((key, rest))
    return out


def baseline_args(values: Sequence[str], runs: Sequence[RunRecord]) -> tuple[dict[str, str], list[RunRecord]]:
    """`--baseline` split into the metadata filters and the runs they name.

    A value that names an exact run (its id, experiment name or `run_id`) is a reference, even when it
    holds `=` (an `--out` directory name can). Any other value with `=` is a metadata filter `KEY=VALUE`.
    """
    where: dict[str, str] = {}
    named: list[RunRecord] = []
    for value in values:
        hits = [r for r in runs if value in (r.name, r.id, r.metadata.get("run_id"))]
        if hits:
            named.extend(hits)
            continue
        key, sep, rest = value.partition("=")
        if not sep:
            raise UsageError(f"--baseline {value!r} matched no run")
        if not (key and rest):
            raise UsageError(f"--baseline takes KEY=VALUE or a run id, got {value!r}")
        where[key] = rest
    return where, named


def tasks_for(terms: Sequence[str], extra_roots: Sequence[Path]) -> list[Task]:
    tasks = resolve(list(terms), extra_roots)
    if not tasks:
        raise UsageError(f"SELECT {' '.join(terms) or '(all)'} matched no tasks")
    return tasks


def summary(results: Sequence[TrialResult]) -> str:
    counts = Counter(r.verdict for r in results)
    return ", ".join(f"{v.value}={counts[v]}" for v in Verdict if counts[v]) or "no trials"


# ---------------------------------------------------------------------------
# run / upload
# ---------------------------------------------------------------------------


def cmd_harnesses(a: argparse.Namespace) -> int:
    from parallax.extensions import check_lanes
    from parallax.harnesses.base import known_names, load_harness
    from parallax.planning import harness_isolation, not_applicable, selected_tasks

    names = sorted(known_names())
    tasks = None
    if a.harness is not None:
        if a.harness not in names:
            raise UsageError(f"unknown harness {a.harness!r}; see parallax harnesses")
        names = [a.harness]
        tasks = selected_tasks(tasks_for(a.select, a.tasks), include_xfail=False)
        check_lanes(tasks, names, 1)
    print("Declared capabilities only. Runtime and authentication untested.")
    for name in names:
        try:
            info = load_harness(name).info
        except Exception as exc:  # plugin errors can contain private configuration
            print(f"{name}  unavailable ({type(exc).__name__})")
            if tasks is not None:
                return ENVIRONMENT
            continue
        caps = ", ".join(sorted(info.capabilities)) or "none"
        print(f"{name}  {info.kind}  {info.cost_source}  {caps}")
        if tasks is not None:
            eligible = 0
            for task in tasks:
                if reason := not_applicable(task, info, a.isolation):
                    print(f"  {task.id}  NA: {reason}")
                else:
                    eligible += 1
            print(f"{eligible}/{len(tasks)} eligible with {harness_isolation(info, a.isolation)} isolation")
    return OK


def preview_run(
    tasks: Sequence[Task],
    harnesses: Sequence[str],
    models: Sequence[str | None],
    pinned: Sequence[tuple[str, str]],
    a: argparse.Namespace,
    out: Path,
) -> None:
    """`--dry-run`: the run's static trial matrix, each trial that cannot be attempted with its reason."""
    from parallax.extensions import check_lanes
    from parallax.planning import DeclaredArm, matrix, not_applicable, only_pairs, selected_tasks

    chosen = selected_tasks(tasks, include_xfail=a.include_xfail)
    check_lanes(chosen, harnesses, a.concurrency)
    arms = [DeclaredArm(name, load_harness(name).info) for name in harnesses]
    slots = only_pairs(matrix(chosen, arms, models, a.repeats), pinned)
    skipped = 0
    for slot in slots:
        na = not_applicable(slot.task, slot.harness.info, a.isolation)
        skipped += na is not None
        line = f"{slot.task.id} {slot.harness.name} {slot.model or '-'} #{slot.repeat}"
        print(line if na is None else f"{line} NA: {na}")
    print(f"{len(slots)} trials ({skipped} NA) -> {out}")


def cmd_run(a: argparse.Namespace) -> int:
    from parallax.models import RunManifest
    from parallax.provenance import check_caller_keys
    from parallax.runner import INVALID_EXIT_SHARE, RESULTS, RunOptions, default_out, invalid_share, latest_results, run
    from parallax.track.projection import META_VALUE_MAX, check_meta
    from parallax.track.sink import connect
    from parallax.track.upload import SEAL, seal, upload_finished

    # Resolved so resuming via a symlink keeps the real run id (and docker network name).
    out: Path = a.resume.resolve() if a.resume else a.out or default_out()
    if a.resume and not (out / "manifest.json").is_file():
        raise UsageError(f"--resume {a.resume}: not a run directory (no manifest.json)")
    if a.resume and (out / SEAL).is_file():
        raise UsageError(
            f"--resume {a.resume}: the run is finished and waiting to upload; use parallax upload --resume"
        )
    if a.run_id is not None and not 0 < len(a.run_id) <= META_VALUE_MAX:
        raise UsageError(f"--run-id takes 1 to {META_VALUE_MAX} characters, got {len(a.run_id)}")
    if a.world_port is not None and a.isolation is not Isolation.REMOTE:
        raise UsageError("--world-port pins the world server for a tunnel: it needs --isolation remote")
    tasks = tasks_for(a.select, a.tasks)
    harnesses = csv(a.harness)
    models: tuple[str | None, ...] = csv(a.model) if a.model else (None,)
    extra = dict(pairs(a.provenance, "--provenance"))
    pinned = tuple(pairs(a.pair, "--pair"))
    meta = dict(pairs(a.meta, "--meta"))
    check_meta(meta)
    try:
        check_caller_keys(extra)
    except ValueError as exc:
        raise UsageError(f"--provenance: {exc}") from exc
    opts = RunOptions(
        out=out, repeats=a.repeats, isolation=a.isolation, concurrency=a.concurrency,
        world_public_url=a.world_public_url, world_port=a.world_port, judge=csv(a.judge) if a.judge else (),
        include_xfail=a.include_xfail, selection=" ".join(a.select), provenance_extra=extra,
        pairs=pinned, retry_invalid=a.retry_invalid, turn_timeout_s=a.turn_timeout, retry_wait_s=a.retry_wait,
        budget_usd=a.budget, reserve_usd=a.reserve, budget_journal=a.budget_journal, videos=a.videos,
        run_id=a.run_id,
    )  # fmt: skip
    if a.dry_run:
        opts.validate_budget()
        preview_run(tasks, harnesses, models, pinned, a, out)
        return OK
    if a.scheduler == "inspect":
        from importlib.util import find_spec

        if find_spec("inspect_ai") is None:
            raise HarnessError("--scheduler inspect requires inspect-ai (see docs/inspect.md)")
    # Refuse before spending anything: a run Langfuse cannot take has nowhere to go.
    connect(write=True)
    try:
        if a.scheduler == "inspect":
            from parallax.inspect_ai import schedule

            run_dir = run(tasks, harnesses, models, opts, schedule=schedule)
        else:
            run_dir = run(tasks, harnesses, models, opts)
    except KeyboardInterrupt:
        # A deadline or a cancelled job ends the run after its teardown: the trials that finished are evidence too.
        # The run itself stays unsealed so `--resume` can finish it, and nothing here may replace the interrupt.
        if (out / RESULTS).is_file() and (out / RESULTS).stat().st_size and (out / "manifest.json").is_file():
            try:
                upload_finished(out, dataset=a.dataset, note=a.note, meta=meta)
            except Exception as exc:  # noqa: BLE001 - the interrupt is the outcome; this is a best-effort extra
                print(f"parallax: the finished trials were not uploaded: {exc}", file=sys.stderr)
        raise
    # Latest row per key: a transient-invalid trial's failed attempt is evidence, not a second trial.
    results = latest_results(run_dir / RESULTS)
    share = invalid_share(results)
    print(f"{run_dir.name}: {summary(results)}")
    manifest = RunManifest.model_validate_json((run_dir / "manifest.json").read_text())
    seal(run_dir, dataset=a.dataset, note=a.note, meta=meta)
    if (status := upload_one(run_dir)) != OK:
        return status
    if manifest.judge_stop is not None:
        return FAILED
    if share > INVALID_EXIT_SHARE:
        print(
            f"INVALID share {share:.0%} exceeds {INVALID_EXIT_SHARE:.0%}: the run measures the environment, not the agent"
        )
        return FAILED
    return OK


def upload_one(run_dir: Path) -> int:
    from parallax.track.upload import upload

    try:
        done = upload(run_dir)
    except LANGFUSE_ERRORS as exc:
        print(f"parallax: {exc}\nretry with: parallax upload --resume", file=sys.stderr)
        return ENVIRONMENT
    for name, _, url in done.experiments:
        print(f"  {name}\n    {url}")
    return OK


def cmd_upload(a: argparse.Namespace) -> int:
    from parallax.track.upload import pending

    waiting = pending(a.root)
    if not waiting:
        print(f"nothing pending under {a.root}")
        return OK
    return max(upload_one(run_dir) for run_dir in waiting)


# ---------------------------------------------------------------------------
# show / compare
# ---------------------------------------------------------------------------


def cmd_show(a: argparse.Namespace) -> int:
    from parallax.track.sink import connect, find_runs, list_runs, load_tasks

    if a.evidence is not None and a.run is None:
        raise UsageError("--evidence needs a RUN: `parallax show RUN --evidence DIR`")
    if a.task is not None and a.evidence is None:
        raise UsageError("--task selects what --evidence unpacks: `parallax show RUN --evidence DIR --task ID`")
    client, _ = connect(write=False)
    listing = list_runs(client, a.dataset)
    if a.run is None:
        for run in listing.runs[: a.limit]:
            scores = ", ".join(f"{k} {run.scores[k]:.0%}" for k in ("pass_at_1", "pass_all_repeats") if k in run.scores)
            print(f"{run.started_at:%Y-%m-%d %H:%M}  {run.row.replace('|', '/'):40}  {scores:38}  {run.name}")
        if note := listing.skipped_note():
            print(note)
        return OK
    unpacked = 0
    for run in find_runs(listing.runs, a.run):
        if a.evidence is not None:
            unpacked += download_evidence(client, run, a.evidence, a.task)
            continue
        loaded = load_tasks(client, run)
        print(f"{run.name}  ({run.id})")
        for key, task in sorted(loaded.tasks.items()):
            cost = "unknown" if task.cost_usd is None else f"{task.cost_usd:.4f} USD"
            print(f"  {key:40} {' '.join(f'{v:.0f}' for v in task.verdicts) or 'no valid repeat':12} {cost}")
    if a.evidence is not None and not unpacked:
        raise TrackError(f"no task {a.task!r} in {a.run}; `parallax show {a.run}` lists them")
    return OK


def download_evidence(client: Langfuse, run: RunRecord, out: Path, only: str | None) -> int:
    """Unpack each task's uploaded evidence zip into `out/<row>/<task>@v<N>/`; `parallax run` deletes its local run
    folder once Langfuse holds it, so this is the only way back to a trial's trajectory, logs and ledger."""
    from parallax.track.projection import ItemInput
    from parallax.track.report import extract_evidence
    from parallax.track.sink import EVIDENCE, decode, experiment_items, media_bytes

    found = 0
    for item in experiment_items(client, run.id, "core,io"):
        task = ItemInput.model_validate(decode(item.input))
        if only is not None and only != task.task_id:
            continue
        output = decode(item.output)
        content = media_bytes(client, output.get(EVIDENCE) if isinstance(output, dict) else None)
        if content is None:
            raise TrackError(f"{run.name}/{task.task_id}: Langfuse holds no evidence zip for this task")
        dest = out / run.row.replace("|", "-") / f"{task.task_id}@v{task.task_version}"
        if not dest.resolve().is_relative_to(out.resolve()):
            raise TrackError(f"{run.name}/{task.task_id}: evidence destination {dest} resolves outside {out}")
        if dest.exists() and any(dest.iterdir()):
            raise TrackError(
                f"{run.name}/{task.task_id}: {dest} already holds evidence; remove it or pass another directory"
            )
        extract_evidence(content, dest)
        print(dest)
        found += 1
    return found


def cmd_report(a: argparse.Namespace) -> int:
    from parallax.models import Verdict
    from parallax.track.projection import ItemInput, ItemOutput
    from parallax.track.report import Reasons, evidence_reasons, render
    from parallax.track.sink import EVIDENCE, connect, decode, experiment_items, find_runs, list_runs, media_bytes

    client, project = connect(write=False)
    links = pairs(a.link, "--link")
    for run in find_runs(list_runs(client, a.dataset).runs, a.run):
        items, reasons = [], Reasons()
        for item in experiment_items(client, run.id, "core,io"):
            output = decode(item.output)
            task, result = ItemInput.model_validate(decode(item.input)), ItemOutput.model_validate(output)
            items.append((task, result))
            quotable = any(
                r.verdict is Verdict.FAIL or (r.verdict is Verdict.INVALID and r.invalid_reason_sha256)
                for r in result.repeats
            )
            evidence = (
                media_bytes(client, output.get(EVIDENCE))
                if a.reasons and quotable and isinstance(output, dict)
                else None
            )
            if evidence is not None:
                reasons |= evidence_reasons(evidence)
        print(render(run, items, [("Langfuse experiment", project.experiment_url(run.id)), *links], reasons))
    return OK


def cmd_pair(a: argparse.Namespace) -> int:
    from parallax.track.paired import local_report, paired_report, product
    from parallax.track.projection import ItemInput, ItemOutput
    from parallax.track.sink import connect, decode, experiment_items, list_runs

    if a.left == a.right:
        raise UsageError("choose two different harnesses")
    if a.local:
        print(local_report(Path(a.run), a.left, a.right))
        return OK
    client, _ = connect(write=False)
    runs = [r for r in list_runs(client, a.dataset).runs if r.metadata.get("run_id") == a.run]

    def items(row: RunRecord) -> list[tuple[ItemInput, ItemOutput]]:
        return [
            (ItemInput.model_validate(decode(item.input)), ItemOutput.model_validate(decode(item.output)))
            for item in experiment_items(client, row.id, "core,io")
        ]

    left, right = product(runs, a.left), product(runs, a.right)
    print(paired_report(left, right, items(left), items(right)))
    return OK


def cmd_compare(a: argparse.Namespace) -> int:
    from parallax.stats import MixedJudgeIdentities
    from parallax.track.compare import (
        Direction,
        RowComparison,
        baseline_for,
        compare_rows,
        identity_of,
        render,
        validity_conflict,
    )
    from parallax.track.rows import identity_conflicts
    from parallax.track.sink import connect, find_runs, list_runs, load_run, run_parts

    client, project_ = connect(write=False)
    listing = list_runs(client, a.dataset)
    runs = listing.runs
    if not runs:
        if note := listing.skipped_note():
            raise TrackError(f"nothing to compare: {note}")
        raise TrackError("nothing is recorded yet; `parallax run` records a run")
    where, named = baseline_args(a.baseline, runs)
    notes: list[str] = []
    results: list[RowComparison] = []
    # A candidate named by one experiment still stands for every part of its run, as the baseline does.
    by_row: dict[str, dict[str, RunRecord]] = {}
    for hit in find_runs(runs, a.candidate or runs[0].metadata["run_id"]):
        for part in run_parts(runs, hit):
            by_row.setdefault(part.row, {})[part.id] = part
    for part_ids in by_row.values():
        parts = list(part_ids.values())
        cand = max(parts, key=lambda r: r.started_at)
        row = cand.row.replace("|", "/")
        before = baseline_for(runs, cand, where, named=named)
        if before is None:
            notes.append(f"{row}: no baseline run to compare against")
            continue
        before_parts = run_parts(runs, before)
        if (invalid := validity_conflict(before_parts, parts)) is not None:
            notes.append(f"{row}: not compared: {invalid}")
            continue
        before, cand = load_run(client, before_parts), load_run(client, parts)
        conflicts = identity_conflicts(
            identity_of(before), identity_of(cand), config_is_treatment=a.allow_config_change
        )
        if conflicts and not a.allow_identity_change:
            notes.append(f"{row}: not compared: {'; '.join(conflicts)} (--allow-identity-change compares anyway)")
            continue
        try:
            comparison = compare_rows(before, cand, seed=a.seed)
        except MixedJudgeIdentities as exc:
            notes.append(f"{row}: not compared: {exc}")
            continue
        if comparison is None:
            notes.append(f"{row}: {before.name} and {cand.name} share no task at the same version")
            continue
        results.append(comparison)
        notes.append(f"{row}: [side by side in Langfuse]({project_.experiment_url(cand.id, against=before.id)})")
    print("\n\n".join([*([render(results)] if results else []), "\n".join(notes)]))
    regressed = sum(c.direction is Direction.REGRESSED for c in results)
    # A gate that could not compare a row has not shown that row is free of regressions.
    uncompared = len(by_row) - len(results)
    if a.verdict_file is not None:
        counts = {"compared": len(results), "uncompared": uncompared, "regressed": regressed}
        try:
            with a.verdict_file.open("x", encoding="utf-8") as verdict_file:
                verdict_file.write(json.dumps(counts) + "\n")
        except OSError as exc:
            raise TrackError(f"could not write comparison verdict to {a.verdict_file}: {exc}") from exc
    return FAILED if a.fail_on_regression and (regressed or uncompared or not results) else OK


# ---------------------------------------------------------------------------
# check / ci
# ---------------------------------------------------------------------------


def cmd_regrade(a: argparse.Namespace) -> int:
    import asyncio

    from parallax.models import RunManifest
    from parallax.regrade import RegradeError, regrade
    from parallax.results import RESULTS, latest_results

    source = a.run.resolve()
    manifest = source / "manifest.json"
    if not manifest.is_file():
        raise UsageError(f"{a.run}: not a run directory (no manifest.json)")
    selection = RunManifest.model_validate_json(manifest.read_text()).selection.split()
    try:
        done = asyncio.run(regrade(source, a.out.resolve(), tasks_for(selection, a.tasks), csv(a.judge), a.concurrency))
    except RegradeError as exc:
        raise UsageError(str(exc)) from exc
    cost = "unpriced" if done.judge_cost_usd is None else f"${done.judge_cost_usd:.4f}"
    print(f"{done.out}: regraded={done.regraded} kept={done.kept} judge_cost={cost}")
    print(summary(latest_results(done.out / RESULTS)))
    print(f"sealed; upload it with: parallax upload --resume --root {done.out.parent}")
    return OK


def cmd_watch(a: argparse.Namespace) -> int:
    from parallax.track.live import LiveSource
    from parallax.track.watch import serve

    serve(LiveSource.from_env(), host=a.host, port=a.port)
    return OK


def cmd_check(a: argparse.Namespace) -> int:
    from parallax.controls import check, render

    tasks = tasks_for(a.select, a.tasks)
    problems = [(t.id, p) for t in tasks for p in lint(t)]
    suites = suite_roots()
    problems += [("suites", p) for p in lint_suites(discover(r for rs in suites.values() for r in rs), suites)]
    for task_id, p in problems:
        print(f"{task_id}: {p}")
    print(f"{len(tasks)} tasks, {len(problems)} problems")
    if problems or a.lint_only:
        return FAILED if problems else OK
    if a.account is not None:
        tasks = [rebind_persona(t, a.account) for t in tasks]
    report = check(tasks, a.isolation)
    print(render(report))
    return OK if report.ok else FAILED


def cmd_ci_init(a: argparse.Namespace) -> int:
    from parallax.ci import write_workflow

    path = write_workflow(
        a.path, suite=a.suite, harness=a.harness, model=a.model, repeats=a.repeats, install=a.install,
        isolation=a.isolation.value, branch=a.branch, force=a.force, runner=a.runner,
        dispatch_runner=a.dispatch_runner, from_checkout=a.from_checkout, queue_label=a.queue_label,
        upstreams=csv(a.upstream), report_sinks=csv(a.report_sink),
    )  # fmt: skip
    print(f"wrote {path}\nnext: set the repository variables and secrets it names, then open a pull request")
    return OK


# ---------------------------------------------------------------------------
# argparse
# ---------------------------------------------------------------------------


def add_select(p: argparse.ArgumentParser) -> None:
    p.add_argument("select", nargs="*", metavar="SELECT", help="suites, task ids/globs/paths, filters")
    p.add_argument("--tasks", type=Path, action="append", default=[], metavar="DIR", help="extra task root")


def add_dataset(p: argparse.ArgumentParser) -> None:
    p.add_argument("--dataset", default=DEFAULT_DATASET, help="Langfuse dataset (default: %(default)s)")


def run_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser("run", help="run tasks against harnesses and record the run in Langfuse")
    add_select(p)
    add_dataset(p)
    p.add_argument("--harness", required=True, help="H[,H]")
    p.add_argument("--model", help="M[,M]")
    p.add_argument(
        "--pair", action="append", default=[], metavar="TASK=MODEL",
        help="run only this task in this model (repeatable); default: every task in every model",
    )  # fmt: skip
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--retry-invalid", type=int, default=1, metavar="N",
        help="re-run a trial that ended INVALID for a transient execution fault, up to N further attempts",
    )  # fmt: skip
    p.add_argument(
        "--retry-wait", type=float, default=0.0, metavar="SECONDS",
        help="wait this long before the first retry round, doubling each round (lets a site outage clear)",
    )  # fmt: skip
    p.add_argument(
        "--budget", type=float, metavar="USD",
        help="campaign spend limit across this run and its resumes: a trial starts only while its --reserve fits",
    )  # fmt: skip
    p.add_argument("--reserve", type=float, metavar="USD", help="what each trial reserves of --budget before it starts")
    p.add_argument(
        "--budget-journal", type=Path, metavar="PATH",
        help="the budget's journal (default: budget.jsonl in the run directory); runs sharing one share its limit",
    )  # fmt: skip
    p.add_argument("--turn-timeout", type=float, metavar="SECONDS", help="kill a turn still running after this")
    p.add_argument("--out", type=Path, help="run directory (default: runs/<timestamp>); deleted once uploaded")
    p.add_argument(
        "--videos", type=Path, metavar="DIR",
        help="keep desktop trials' display videos here, outside the run directory an upload deletes",
    )  # fmt: skip
    p.add_argument(
        "--run-id", metavar="ID",
        help="the id compare, show and report select this run by (default: a resumed run's id, else a fresh uuid); reusing another run's id merges the two",
    )  # fmt: skip
    p.add_argument("--resume", type=Path, metavar="RUN_DIR", help="continue an interrupted run")
    p.add_argument("--scheduler", choices=("local", "inspect"), default="local", help="trial scheduler")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--isolation", type=Isolation, choices=list(Isolation), default=Isolation.DOCKER)
    p.add_argument("--world-public-url")
    p.add_argument(
        "--world-port", type=int, metavar="PORT", help="remote isolation: serve the world on this port (for a tunnel)"
    )
    p.add_argument("--judge", help="M[,M]")
    p.add_argument("--include-xfail", action="store_true")
    p.add_argument(
        "--provenance", action="append", default=[], metavar="KEY=VALUE",
        help="a value only the caller knows, for provenance.json: api_url or <plugin>.<key>",
    )  # fmt: skip
    p.add_argument("--note", default="", help="experiment description, e.g. what changed")
    p.add_argument("--meta", action="append", default=[], metavar="KEY=VALUE", help="extra experiment metadata")
    p.add_argument("--dry-run", action="store_true", help="list the planned trials; run nothing")
    p.set_defaults(func=cmd_run)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="parallax", description="Evaluate agent harnesses against simulated worlds.")
    parser.add_argument("--version", action="version", version=f"parallax {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser(sub)

    p = sub.add_parser("harnesses", help="list installed harness declarations")
    p.set_defaults(func=cmd_harnesses, harness=None)

    p = sub.add_parser("doctor", help="check declared capabilities against tasks")
    p.add_argument("harness")
    add_select(p)
    p.add_argument("--isolation", type=Isolation, choices=list(Isolation), default=Isolation.DOCKER)
    p.set_defaults(func=cmd_harnesses, select=["conformance"])

    p = sub.add_parser("show", help="recorded runs, newest first, or one run task by task")
    p.add_argument("run", nargs="?", help="run id or experiment name")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--task", help="with --evidence, only this task id")
    p.add_argument(
        "--evidence", type=Path, metavar="DIR",
        help="unpack each task's uploaded evidence (trajectory, logs, ledger) of RUN into DIR instead of listing it",
    )  # fmt: skip
    add_dataset(p)
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("report", help="one run as Markdown: its tally and every trial that did not pass, with why")
    p.add_argument("run", help="run id or experiment name")
    p.add_argument(
        "--reasons", action="store_true",
        help="quote failed checks' details (a judge's reasoning) and invalid trials' reasons from their evidence; they can quote the agent's work, so keep it "
        "to reports only people who may read the evidence see",
    )  # fmt: skip
    p.add_argument("--link", action="append", default=[], metavar="LABEL=URL", help="a link under the report")
    add_dataset(p)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("pair", help="compare two harnesses on the same planned trials")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--local", action="store_true", help="read a run directory without connecting to Langfuse")
    source.add_argument("--dataset", default=DEFAULT_DATASET, help="Langfuse dataset (default: %(default)s)")
    p.add_argument("run", help="tracked run id, or run directory with --local")
    p.add_argument("left", help="first harness")
    p.add_argument("right", help="harness to subtract from the first")
    p.set_defaults(func=cmd_pair)

    p = sub.add_parser("compare", help="paired pass@1, cost and time deltas against a baseline run")
    p.add_argument("candidate", nargs="?", help="run id or experiment name (default: the newest run)")
    p.add_argument(
        "--baseline", action="append", default=[], metavar="RUN|KEY=VALUE",
        help="a run id or experiment name, or the newest earlier run whose metadata matches, e.g. branch=main "
        "(default: the previous run)",
    )  # fmt: skip
    p.add_argument(
        "--fail-on-regression", action="store_true",
        help="exit 1 when a row's 95%% CI is below zero, or a row could not be compared",
    )  # fmt: skip
    p.add_argument(
        "--allow-identity-change", action="store_true",
        help="pair runs that measured different things: judge policy, tasks, harness or Parallax revision",
    )  # fmt: skip
    p.add_argument(
        "--allow-config-change", action="store_true",
        help="pair runs whose harness configs differ, when the config is the treatment; every other identity "
        "difference still refuses the pair",
    )  # fmt: skip
    p.add_argument(
        "--verdict-file",
        type=Path,
        metavar="PATH",
        help="write compared, uncompared and regressed row counts as JSON",
    )
    p.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    add_dataset(p)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("upload", help="finish uploads an earlier run could not complete")
    p.add_argument("--resume", action="store_true", required=True)
    p.add_argument("--root", type=Path, default=RUNS, help="where runs wait (default: %(default)s)")
    p.set_defaults(func=cmd_upload)

    p = sub.add_parser("regrade", help="grade a finished run again under another judge, without re-running agents")
    p.add_argument("run", type=Path, help="the run directory to regrade")
    p.add_argument("--out", type=Path, required=True, help="the new run directory (must not exist)")
    p.add_argument("--judge", default="", help="J[,J] OpenRouter ids (default: PARALLAX_JUDGE_MODELS)")
    p.add_argument("--concurrency", type=int, default=8, help="trials graded at once (default: %(default)s)")
    p.add_argument("--tasks", type=Path, action="append", default=[], metavar="DIR", help="extra task root")
    p.set_defaults(func=cmd_regrade)

    p = sub.add_parser("watch", help="a local page of live runs: progress, pass rates, cost and ETA")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(func=cmd_watch)

    p = sub.add_parser("check", help="task lint, then oracle=1, null controls=0 and mutants killed")
    add_select(p)
    p.add_argument("--lint-only", action="store_true", help="lint the tasks; run no controls")
    p.add_argument("--isolation", type=Isolation, choices=[Isolation.HOST, Isolation.DOCKER], default=Isolation.HOST)
    p.add_argument(
        "--account",
        metavar="EMAIL",
        help="run the controls with the user signed in as EMAIL, as an AccountBound harness does",
    )
    p.set_defaults(func=cmd_check)

    ci = sub.add_parser("ci", help="continuous evaluation in GitHub Actions")
    csub = ci.add_subparsers(dest="ci_command", required=True)
    p = csub.add_parser("init", help="write a workflow that evaluates every pull request against main")
    p.add_argument("--suite", required=True, help="the SELECT each run evaluates")
    p.add_argument("--harness", required=True)
    p.add_argument("--model")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--install", default="", help="shell step that installs the harness on the runner")
    p.add_argument("--isolation", type=Isolation, choices=[Isolation.DOCKER, Isolation.HOST], default=Isolation.DOCKER)
    p.add_argument("--branch", default="main", help="the default branch, whose runs are the baseline")
    p.add_argument("--runner", default="ubuntu-24.04", help="runner label for push and pull request runs")
    p.add_argument("--dispatch-runner", help="default runner label for a dispatched campaign (default: --runner)")
    p.add_argument(
        "--queue-label",
        metavar="LABEL",
        help="run a ready pull request only once it carries this label (the merge queue's); without it every ready "
        "pull request runs",
    )
    p.add_argument(
        "--upstream", default="openai,anthropic", metavar="WIRE[,WIRE]",
        help="the meter's wires the repository's models use, from openai and anthropic (default: %(default)s); "
        "an empty value writes no provider key",
    )  # fmt: skip
    p.add_argument(
        "--report-sink", default="issue,webhook", metavar="SINK[,SINK]",
        help="where a branch or dispatched run's report also goes, from issue and webhook (default: %(default)s); "
        "the step summary and a pull request's comment are always written, an empty value adds neither",
    )  # fmt: skip
    p.add_argument(
        "--from-checkout", action="store_true",
        help="run the checked-out commit's Parallax instead of this release (for Parallax's own repository)",
    )  # fmt: skip
    p.add_argument("--path", type=Path, default=Path(".github/workflows/parallax.yml"))
    p.add_argument("--force", action="store_true", help="replace an existing workflow")
    p.set_defaults(func=cmd_ci_init)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    func: Callable[[argparse.Namespace], int] = args.func
    try:
        return func(args)
    except (UsageError, TaskError, SelectError, JudgeConfigError, ValueError, FileExistsError) as exc:
        print(f"parallax: {exc}", file=sys.stderr)
        return USAGE
    except (BoxError, HarnessError, *LANGFUSE_ERRORS) as exc:
        print(f"parallax: environment: {exc}", file=sys.stderr)
        return ENVIRONMENT
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
