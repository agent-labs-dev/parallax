"""Grade a finished run again under another judge, from what its trials recorded; no agent runs again.

A browser trial is graded from its trajectory (the harness's `trial_metadata`, its answers, status and steps) and
the reference date it ran under, all of which the trial directory keeps. A seeded trial is also graded from its world
evidence, workspace snapshots and command outcomes, with the task bound to the persona the trial recorded. Regrading writes a new run directory: a
copy of the source whose judged rows carry the new judge's checks, verdict and identity. A row no judge decided (a
boot error, an interrupted trial) is copied as it was.
"""

from __future__ import annotations

import asyncio
import contextlib
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx
from pydantic import JsonValue

from parallax import provenance
from parallax.box import seed_dir
from parallax.grading import decide, judge_setup, score, trace_evidence, turn_finals
from parallax.judge import JudgeConfig, JudgePanel
from parallax.models import (
    CommandCheck,
    CommandOutcome,
    Evidence,
    FileCheck,
    RunManifest,
    Task,
    Trajectory,
    TrialResult,
    WorldEvidence,
)
from parallax.results import RESULTS, read_results, safe_segment
from parallax.semantic import grade_checks, policy_identity, record_grade
from parallax.task import BINDING, rebind_persona, recorded_persona
from parallax.track.projection import DEFAULT_DATASET
from parallax.track.upload import SEAL, Seal, seal

JUDGMENTS = "judgments.jsonl"


class RegradeError(Exception):
    """The run cannot be regraded as asked."""


@dataclass(frozen=True)
class Regraded:
    out: Path
    regraded: int
    kept: int
    judge_cost_usd: float | None  # None when a judge call reported no price


def saved_evidence(task: Task, trial: Path, traj: Trajectory) -> Evidence:
    """A seeded trial's evidence as the runner assembled it, read back from the files it wrote."""
    evidence = trial / "world_evidence.json"
    if not evidence.is_file():
        raise RegradeError(f"{trial}: no world evidence recorded")
    workspace = trial / "workspace"
    turns = {int(p.parent.name): p for p in (trial / "turns").glob("*/workspace")}
    if workspace.is_dir():
        # A turn the trial never reached has no snapshot of its own: the runner graded it on the final workspace.
        turns |= {
            c.turn: workspace
            for c in task.checks.checks
            if isinstance(c, FileCheck) and c.turn is not None and c.turn not in turns
        }
    verify = {
        c.id: CommandOutcome.model_validate_json(log.read_text())
        for c in task.checks.checks
        if isinstance(c, CommandCheck) and (log := trial / "verify" / f"{safe_segment(c.id)}.log").is_file()
    }
    return Evidence(
        delivered_turns=traj.delivered_turns, answers=traj.answers, finals=turn_finals(traj.answers, traj.steps),
        world=WorldEvidence.model_validate_json(evidence.read_text()),
        workspace=workspace if workspace.is_dir() else None, turn_workspaces=turns,
        seed_files=seed_dir(task) if seed_dir(task).is_dir() else None,
        verify=verify, persona_tz=task.world.user.timezone, approvals=traj.approvals,
    )  # fmt: skip


async def regrade_trial(
    row: TrialResult, task: Task, trial: Path, panel: JudgePanel, config: JudgeConfig | None, client: httpx.AsyncClient
) -> tuple[TrialResult, float | None]:
    """Grade one trial from its directory, rewrite its judgments and result, and return the row and judge cost."""
    traj = Trajectory.model_validate_json((trial / "trajectory.json").read_text())
    notes = traj.extra.get("notes")
    execution: dict[str, JsonValue] = {
        "status": traj.status.value,
        "error": traj.error,
        "notes": list(notes) if isinstance(notes, list) else [],
        **trace_evidence(traj.steps, traj.extra),
    }
    execution.update({key: row.details[key] for key in ("run_date", "today") if key in row.details})
    product = traj.extra.get("harness_metadata")
    ev = None
    if task.seed is not None:
        # Graded as the trial ran it: bound to the account the harness supplied, which the task hash does not name.
        if (persona := recorded_persona(trial)) is None:
            raise RegradeError(f"{trial}: no {BINDING} recorded; the persona the trial was graded as is unknown")
        task = rebind_persona(task, persona)
        ev = saved_evidence(task, trial, traj)
    g = await grade_checks(
        task, ev, panel, config, row.model, client=client, execution=execution,
        product=product if isinstance(product, dict) else None, answers=traj.answers,
    )  # fmt: skip
    (trial / JUDGMENTS).unlink()
    record_grade(trial / JUDGMENTS, task, g)
    verdict, reason = decide(
        None, traj.execution_invalid_reasons, traj.status, g.checks, execution_valid=g.execution_valid
    )
    new = row.model_copy(
        update={
            "verdict": verdict,
            "invalid_reason": reason,
            "checks": g.checks,
            "score": g.score if g.score is not None else score(g.checks) if g.checks else 0.0,
            "judge": panel.models,
            "judge_same_family": g.same_family,
            "judge_identity": g.judge_identity,
        }
    )
    (trial / "result.json").write_text(new.model_dump_json(indent=2), encoding="utf-8")
    costs = [j.cost() for j in g.judgments]
    unpriced = g.unpriced_calls + sum(n for _, n in costs)
    return new, None if unpriced else sum(known for known, _ in costs)


async def regrade(
    source: Path,
    out: Path,
    tasks: Sequence[Task],
    judge: Sequence[str],
    concurrency: int = 8,
    client: httpx.AsyncClient | None = None,
) -> Regraded:
    """Copy the run at `source` to `out` and grade every judged trial there again under `judge`."""
    if not (source / "manifest.json").is_file():
        raise RegradeError(f"{source}: not a run directory (no manifest.json)")
    if out.exists():
        raise RegradeError(f"{out} already exists")
    if out.resolve().is_relative_to(source.resolve()):
        raise RegradeError(f"{out} is inside the source run, which a regrade never changes")
    if concurrency < 1:
        raise RegradeError(f"concurrency must be at least 1, got {concurrency}")
    panel, config = judge_setup(judge)
    if panel is None:
        raise RegradeError("regrading needs a judge panel (--judge or PARALLAX_JUDGE_MODELS)")
    manifest = RunManifest.model_validate_json((source / "manifest.json").read_text())
    by_id = {t.id: t for t in tasks}
    # The task as it was run: a changed task would be graded against checks the agent never saw.
    for task_id, task_hash in manifest.tasks:
        if task_id not in by_id:
            raise RegradeError(f"task {task_id} is not in the selection; select the run's tasks")
        if by_id[task_id].hash != task_hash:
            raise RegradeError(f"task {task_id} changed since the run (hash {task_hash[:12]})")
    # Built beside `out` and renamed into place only when complete, so a failed regrade leaves no half-written run.
    work = out.with_name(f".{out.name}.partial")
    if work.exists():
        raise RegradeError(f"{work} is left from an interrupted regrade; remove it and run again")
    # Without the source's upload seal: the copy is a new run, sealed below once its grades are written.
    shutil.copytree(source, work, ignore=shutil.ignore_patterns(SEAL))
    try:
        done = await regrade_rows(work, by_id, panel, config, concurrency, client)
        write_run(
            work, out.name, manifest, [by_id[task_id] for task_id, _ in manifest.tasks], panel, [r for r, _, _ in done]
        )
        sealed = Seal.model_validate_json((source / SEAL).read_text()) if (source / SEAL).is_file() else None
        seal(
            work,
            dataset=sealed.dataset if sealed is not None else DEFAULT_DATASET,
            note=f"{manifest.run_id} regraded by {','.join(panel.models)}",
            meta=sealed.meta if sealed is not None else {},
        )
    except BaseException:
        shutil.rmtree(work)
        raise
    work.rename(out)
    costs = [c for _, c, judged in done if judged]
    total = None if None in costs else sum(c for c in costs if c is not None)
    return Regraded(out=out, regraded=len(costs), kept=len(done) - len(costs), judge_cost_usd=total)


async def regrade_rows(
    run: Path,
    by_id: dict[str, Task],
    panel: JudgePanel,
    config: JudgeConfig | None,
    concurrency: int,
    client: httpx.AsyncClient | None,
) -> list[tuple[TrialResult, float | None, bool]]:
    """Every row of `run` with its judge cost and whether it was graded again."""
    gate = asyncio.Semaphore(concurrency)

    async def one(row: TrialResult, http: httpx.AsyncClient) -> tuple[TrialResult, float | None, bool]:
        # Only a row a judge decided is decided again; its judgments journal is the record that one did. A kept row
        # names no panel, since none decided it and the source's panel is not this run's.
        if row.dir is None or not (run / row.dir / JUDGMENTS).is_file():
            return row.model_copy(update={"judge": ()}), 0.0, False
        async with gate:
            new, cost = await regrade_trial(row, by_id[row.task_id], run / row.dir, panel, config, http)
        return new, cost, True

    async with contextlib.AsyncExitStack() as stack:
        http = client if client is not None else await stack.enter_async_context(httpx.AsyncClient(timeout=120))
        return list(await asyncio.gather(*(one(r, http) for r in read_results(run / RESULTS))))


def write_run(
    run: Path, run_id: str, manifest: RunManifest, tasks: Sequence[Task], panel: JudgePanel, rows: Sequence[TrialResult]
) -> None:
    """The regraded run's results, manifest and provenance, naming `panel` and the identity it grades under."""
    (run / RESULTS).write_text("".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8")
    identity = policy_identity(tasks, panel)
    regraded = manifest.model_copy(update={"run_id": run_id, "judge": panel.models, "grading_policy": identity})
    (run / "manifest.json").write_text(regraded.model_dump_json(indent=2), encoding="utf-8")
    if (run / provenance.PROVENANCE).is_file():
        prov = provenance.read(run)
        extra = {**prov.extra, "parallax.regraded_from": manifest.run_id}
        provenance.write(run, prov.model_copy(update={"judge_policy": identity, "extra": extra}))
