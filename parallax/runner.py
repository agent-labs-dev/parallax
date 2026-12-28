"""Campaign planning, admission, retries, resume and publication of trial results."""

from __future__ import annotations

import asyncio
import os
import secrets
import sys
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from parallax import __version__, extensions, provenance
from parallax.box import BoxError, BoxKind, box_kind, open_box
from parallax.grading import EXECUTION_FAULTS, judge_setup
from parallax.harnesses import base as registry
from parallax.harnesses.base import HarnessError, credentials_unusable, harness_config_hash
from parallax.judge import JudgeConfig
from parallax.lifecycle import run_to_teardown
from parallax.meter import DEFAULT_UPSTREAM, CampaignBudget
from parallax.models import (
    ENVIRONMENT_INTERRUPTION,
    CostSource,
    HarnessInfo,
    Isolation,
    JudgeStop,
    Model,
    RunManifest,
    Task,
    TrialResult,
    Verdict,
    fingerprint,
)
from parallax.planning import (
    DeclaredArm,
    HarnessPlan,
    TrialPlan,
    harness_isolation,
    matrix,
    only_pairs,
    selected_tasks,
)
from parallax.recording import TrialRun, redact, secret_values
from parallax.recording import model_flags as model_flags
from parallax.results import RESULTS as RESULTS
from parallax.results import attempts_recorded, read_results
from parallax.results import latest_results as latest_results
from parallax.scheduling import Schedule, dispatch, local
from parallax.semantic import policy_identity
from parallax.services import services
from parallax.track.live import LiveFeed
from parallax.track.live import label as live_label
from parallax.trials import Session

BUDGET_JOURNAL = "budget.jsonl"
INVALID_EXIT_SHARE = 0.10
# Every reason a trial's own execution can go INVALID for and another attempt can plausibly avoid (a run whose status
# is in `EXECUTION_FAULTS` is retried whatever else is undecided; see `transient_invalid`). A
# reason outside this list is not retried, because re-running cannot measure anything new: a harness or
# box the run could not open would fail its probe again, missing evidence describes the trial's own
# world state, a validity rejection is a judgment of the evidence that attempt produced, and a failed
# teardown would strand more of the harness's remote resources rather than fewer.
RETRYABLE_INVALID = (
    "boot_error",
    "start: ",  # the harness's start raised; `finish` records it as the boot_error detail
    "box: ",  # the trial's box could not be opened
    "execution incomplete: ",
    "world registration failed: ",
    "world control failed mid-trial: ",
    "box clock could not follow the world to ",
    "world evidence unavailable: ",
    "world internal error: ",
    "meter unreachable: ",
    ENVIRONMENT_INTERRUPTION,  # a site or provider outage the harness reported; waited out (`retry_wait_s`)
)
NEVER_RETRYABLE_INVALID = (
    " box unavailable: ",
    "harness unavailable: ",
    "harness teardown failed: ",
    "semantic judge rejected execution validity",
    "teardown failed for ",
)


class RunOptions(Model):
    out: Path
    repeats: int = 1
    isolation: Isolation = Isolation.DOCKER
    concurrency: int = 4
    world_public_url: str | None = None
    world_port: int | None = None  # remote isolation: the fixed port a tunnel points at (None: any free port)
    judge: tuple[str, ...] = ()
    include_xfail: bool = False
    # Further attempts for a trial that ended INVALID for a transient execution fault (RETRYABLE_INVALID).
    retry_invalid: int = 1
    turn_timeout_s: float | None = None  # None: a turn ends when the product ends it
    selection: str = ""
    quiet: bool = False
    # Recorded in provenance.json: values only the caller knows.
    provenance_extra: dict[str, str] = {}
    # (task id, model) pairs: run only these trials of the task x model product. Empty: the whole product.
    pairs: tuple[tuple[str, str], ...] = ()
    # Seconds before the first retry round; each later round waits twice the one before. 0: retry at once.
    retry_wait_s: float = 0.0
    # The campaign's spend limit in USD across this run directory and every resume of it (`meter.CampaignBudget`);
    # None runs unbudgeted. Each trial reserves `reserve_usd` before it starts, settled from its cost after.
    budget_usd: float | None = None
    reserve_usd: float | None = None
    # Where the budget's journal lives; None: `budget.jsonl` in this run directory. Runs run one after another on one
    # journal share one limit, so several run directories (arms that need different models) spend one budget.
    budget_journal: Path | None = None
    # Where desktop trials' videos are kept, one per trial directory name; None keeps each in its trial directory,
    # which an upload deletes. A separate directory outlives the upload, for a workflow artifact.
    videos: Path | None = None
    # The id `compare`, `show` and `report` select the tracked run by (its `run_id` metadata), chosen by whoever
    # submits the run; None keeps a resumed run's id, else records the run's container label uuid.
    run_id: str | None = None

    def validate_budget(self) -> None:
        if (self.budget_usd is None) != (self.reserve_usd is None):
            raise ValueError(
                "a campaign budget needs both its limit (--budget) and each trial's reservation (--reserve)"
            )
        if self.budget_journal is not None and self.budget_usd is None and not self.budget_journal.is_file():
            # A named journal is a budget to reopen; without limits to create it, a missing one must not mean no budget.
            raise ValueError(
                f"no campaign budget journal at {self.budget_journal}; pass --budget and --reserve to start one"
            )


def probe_tasks(tasks: Sequence[Task], info: HarnessInfo, isolation: Isolation) -> dict[BoxKind, Task]:
    """One task per kind of box the trials will run in: a remote harness with a device box runs
    some trials in the host's install and others in its image, and each must be probed."""
    by_kind: dict[BoxKind, Task] = {}
    for task in tasks:
        by_kind.setdefault(box_kind(task.meta.requires, info, isolation), task)
    return by_kind


async def plan_harness(name: str, tasks: Sequence[Task], run_isolation: Isolation, network: str | None) -> HarnessPlan:
    """Load a harness and learn its version in a throwaway box per box kind the tasks need. A kind
    whose probe fails makes only its own trials INVALID; every kind failing, or two kinds reporting
    different versions, makes all of them INVALID, not a crash."""
    harness = registry.load_harness(name)
    info, cfg = harness.info, harness_config_hash(harness)
    if (reason := credentials_unusable(info, os.environ)) is not None:
        return HarnessPlan(name=name, info=info, version=None, config_hash=cfg, unavailable=reason)
    isolation = harness_isolation(info, run_isolation)
    versions: set[str] = set()
    failed: dict[BoxKind, str] = {}
    for kind, task in probe_tasks(tasks, info, isolation).items():
        try:
            box = await open_box(task, info, isolation, network)
            try:
                versions.add(await harness.version(box))
            finally:
                await box.close()
        except (HarnessError, BoxError, OSError) as exc:
            failed[kind] = str(exc)
    if not versions:
        reason = "; ".join(f"{kind} box: {why}" for kind, why in failed.items())
        return HarnessPlan(name=name, info=info, version=None, config_hash=cfg, unavailable=reason)
    if len(versions) != 1:
        found = ", ".join(sorted(versions))
        reason = f"host install and device image report different versions ({found}); install one version"
        return HarnessPlan(name=name, info=info, version=None, config_hash=cfg, unavailable=reason)
    (version,) = versions
    return HarnessPlan(name=name, info=info, version=version, config_hash=cfg, unavailable_boxes=failed)


def plan_trials(
    tasks: Sequence[Task], harnesses: Sequence[HarnessPlan], models: Sequence[str | None], opts: RunOptions
) -> list[TrialPlan]:
    plans: list[TrialPlan] = []
    policy = policy_identity(tasks)
    for slot in matrix(tasks, harnesses, models, opts.repeats):
        task, hp = slot.task, slot.harness
        key = fingerprint(
            task.hash, hp.name, hp.version or "unavailable", hp.config_hash, slot.model, slot.repeat, opts.judge,
            f"{__version__}:{policy}", isolation=opts.isolation, capabilities=hp.info.capabilities,
        )  # fmt: skip
        plans.append(TrialPlan(task=task, harness=hp, model=slot.model, repeat=slot.repeat, key=key))
    return plans


def transient_invalid(result: TrialResult) -> bool:
    """Whether an INVALID trial is an execution fault another attempt can plausibly avoid.

    Every reason the row carries must be one the runner itself recorded for a fault of that attempt. A
    reason outside `RETRYABLE_INVALID` keeps the trial as it stands: the run could not open that harness
    or box, the trial's own world state lacked the evidence a check needed, or the semantic judge
    rejected the execution it produced. A failed teardown is never retried, because a second attempt
    would strand more of the harness's remote resources rather than fewer. A run whose status is in `EXECUTION_FAULTS`
    is the exception to the world-state rule: its missing evidence is a consequence of the fault, so it is retried.
    """
    if result.verdict is not Verdict.INVALID or not result.invalid_reason:
        return False
    # `decide` joins every reason it found with "; ", and appends this qualifier to a short-execution row.
    reasons = [
        r.strip()
        for r in result.invalid_reason.split(";")
        if r.strip() and r.strip() != "attribution requires semantic judging"
    ]
    if any(never in reason for reason in reasons for never in NEVER_RETRYABLE_INVALID):
        return False
    if result.status in EXECUTION_FAULTS:
        # The run faulted in execution, so whatever else is undecided is a consequence another attempt can avoid.
        return bool(reasons)
    return bool(reasons) and all(reason.startswith(RETRYABLE_INVALID) for reason in reasons)


def completed_keys(run_dir: Path, plans: Sequence[TrialPlan]) -> set[str]:
    """Keys to skip on resume. A planned trial whose stored key differs means an input changed (task,
    harness version, config, judge, parallax, isolation): the old file is rotated, never mixed in."""
    path = run_dir / RESULTS
    rows = latest_results(path)
    planned = {p.identity: p.key for p in plans}
    stale = [r for r in rows if planned.get((r.task_id, r.harness, r.model, r.repeat), r.key) != r.key]
    if stale:
        print(
            f"warning: {len(stale)} stored result(s) no longer match their fingerprint "
            f"(e.g. {stale[0].task_id}/{stale[0].harness}); moving {RESULTS} to {RESULTS}.stale",
            file=sys.stderr,
        )
        path.replace(path.with_name(f"{RESULTS}.stale"))
        return set()
    return {r.key for r in rows if r.verdict is not Verdict.INVALID}


def default_out() -> Path:
    return Path("runs") / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def model_egress_hosts(environ: Mapping[str, str]) -> tuple[str, ...]:
    hosts = {
        host
        for wire, default in DEFAULT_UPSTREAM.items()
        if (host := urlsplit(environ.get(f"PARALLAX_UPSTREAM_{wire.upper()}") or default).hostname) is not None
    }
    return tuple(sorted(hosts))


def live_session(out: Path) -> str:
    """The run directory's live feed session: the one its manifest already holds on a resume, else a new one. The
    directory name stays readable in it; the suffix keeps runs whose directories share a name apart."""
    manifest = out / "manifest.json"
    if manifest.is_file() and (kept := RunManifest.model_validate_json(manifest.read_text()).live_session):
        return kept
    return f"{out.name}-{secrets.token_hex(4)}"


def tracked_run_id(out: Path, chosen: str | None, fresh: str) -> str:
    """The id `show`, `compare` and `report` select the run by: the caller's choice, else the one its manifest already
    holds on a resume (so the resumed trials join the same run), else the run's fresh container uuid."""
    if chosen:
        return chosen
    manifest = out / "manifest.json"
    if manifest.is_file():
        return RunManifest.model_validate_json(manifest.read_text()).run_id
    return fresh


def manifest_for(
    opts: RunOptions, plans: Sequence[TrialPlan], harnesses: Sequence[HarnessPlan], session: str, run_id: str
) -> RunManifest:
    tasks = {p.task.id: p.task.hash for p in plans}
    by_model: dict[str, set[str]] = {}
    if opts.pairs:
        for task_id, model in opts.pairs:
            by_model.setdefault(model, set()).add(task_id)
    return RunManifest(
        run_id=run_id, live_session=session, created_at=datetime.now(UTC), parallax_version=__version__,
        harnesses=tuple(h.info for h in harnesses),
        models=tuple(dict.fromkeys(p.model for p in plans)), tasks=tuple(sorted(tasks.items())),
        tasks_by_model={model: tuple(sorted(ids)) for model, ids in by_model.items()},
        repeats=opts.repeats, judge=opts.judge, isolation=opts.isolation, selection=opts.selection,
        grading_policy=policy_identity(list({p.task.id: p.task for p in plans}.values())),
    )  # fmt: skip


async def run_async(
    tasks: Sequence[Task],
    harnesses: Sequence[str],
    models: Sequence[str | None],
    opts: RunOptions,
    *,
    schedule: Schedule = local,
) -> Path:
    chosen = selected_tasks(tasks, include_xfail=opts.include_xfail)
    extensions.check_lanes(chosen, harnesses, opts.concurrency)
    opts.validate_budget()
    panel, judge_config = judge_setup(opts.judge)
    opts = opts.model_copy(update={"judge": panel.models if panel else ()})
    infos = [registry.load_harness(h).info for h in harnesses]
    arms = [DeclaredArm(name, info) for name, info in zip(harnesses, infos, strict=True)]
    only_pairs(matrix(chosen, arms, models, opts.repeats), opts.pairs)  # a bad matrix fails before anything boots
    need_meter = any(i.cost_source is CostSource.METERED for i in infos)
    # A fresh uuid per run (never the output basename, which two runs can share): it names the run's sidecar and
    # network, labels every task container this run starts, is manifest.json's run_id unless the caller chose one or a
    # resume keeps its own, and cleanup sweeps only what carries it, so a same-named run's are untouched.
    run_uuid = uuid.uuid4().hex
    async with services(
        opts.isolation,
        opts.world_public_url,
        need_meter,
        run_uuid,
        opts.world_port,
        model_egress_hosts(os.environ),
        {harness: info.egress_hosts for harness, info in zip(harnesses, infos, strict=True)},
    ) as svc:
        plans_h = [await plan_harness(h, chosen, opts.isolation, svc.network) for h in harnesses]
        plans = only_pairs(plan_trials(chosen, plans_h, models, opts), opts.pairs)
        opts.out.mkdir(parents=True, exist_ok=True)  # only now: a run interrupted in setup leaves no husk
        feed_session = live_session(opts.out)
        tracked = tracked_run_id(opts.out, opts.run_id, run_uuid)
        manifest_path = opts.out / "manifest.json"
        manifest = manifest_for(opts, plans, plans_h, feed_session, tracked)
        manifest_path.write_text(manifest.model_dump_json(indent=2))
        prov = provenance.collect(opts.out, opts.provenance_extra)
        provenance.write(opts.out, prov)
        done = completed_keys(opts.out, plans)
        recorded = attempts_recorded(opts.out / RESULTS)
        todo = start_order([replace(p, attempt=recorded.get(p.key, 0)) for p in plans if p.key not in done])
        budget = None
        journal = opts.budget_journal or opts.out / BUDGET_JOURNAL
        if opts.budget_usd is not None and opts.reserve_usd is not None:
            budget = CampaignBudget(opts.budget_usd, opts.reserve_usd, journal)
        elif journal.is_file():
            budget = CampaignBudget.from_journal(journal)
        session = Session(
            svc, opts.out, panel, judge_config, opts.turn_timeout_s, budget, opts.videos, run_id=run_uuid,
            trace_session=feed_session,
        )  # fmt: skip
        session.live = LiveFeed.open(feed_session, tracked)
        if session.live is not None:
            print(f"langfuse session: {session.live.session_url}", file=sys.stderr)
            session.live.run_started(
                total=len(plans), already_done=len(plans) - len(todo), concurrency=max(1, opts.concurrency),
                labels=sorted({live_label(p.harness.name, p.model) for p in plans}), kept=sorted({p.key for p in plans} - {p.key for p in todo}),
                planned=[p.key for p in todo],
            )  # fmt: skip
        from parallax.harbor_tasks import sweep_run_containers

        await sweep_run_containers(session.run_id)  # containers a crashed earlier run left behind
        try:
            initial = await execute_all(session, todo, opts, retries_left=opts.retry_invalid, schedule=schedule)
            runs = {r.result.key: r for r in initial}
            runs = await retry_transient_invalid(session, todo, runs, opts, schedule=schedule)
            if judge_config is not None and (reason := judge_config.daily_cap_reason) is not None:
                stopped = JudgeStop(reason=reason, unstarted_trials=len(todo) - len(runs))
                manifest_path.write_text(manifest.model_copy(update={"judge_stop": stopped}).model_dump_json(indent=2))
                print(
                    f"Judge stopped: {stopped.reason}; {stopped.unstarted_trials} trial(s) never started",
                    file=sys.stderr,
                )
        finally:
            await sweep_run_containers(session.run_id)
            if session.live is not None:
                session.live.run_finished()
            if budget is not None:
                budget.close()
    served = provenance.served_models(read_results(opts.out / RESULTS))
    provenance.write(opts.out, prov.model_copy(update={"served_models": served}))
    return opts.out


def expected_turns(task: Task) -> int:
    """The run's duration prior for a task: each step and each scheduled fire is one agent turn."""
    return len(task.turns) + len(task.meta.fires)


def start_order(plans: Sequence[TrialPlan]) -> list[TrialPlan]:
    """The order `execute_all` admits trials: most expected turns first, so the slowest trials do
    not start last and set the run's tail. The sort is stable, so equal tasks keep their plan order,
    and each task's trials for every harness, model and repeat start side by side."""
    first: dict[str, int] = {}
    for i, plan in enumerate(plans):
        first.setdefault(plan.task.id, i)
    return sorted(plans, key=lambda p: (-expected_turns(p.task), first[p.task.id]))


def blocked_by_judge(config: JudgeConfig | None, plan: TrialPlan) -> bool:
    if config is None or config.daily_cap_reason is None:
        return False
    policy = extensions.grading_policy(plan.task)
    return policy is None or policy.uses_shared_judge


async def retry_transient_invalid(
    session: Session,
    plans: Sequence[TrialPlan],
    runs: dict[str, TrialRun],
    opts: RunOptions,
    *,
    schedule: Schedule = local,
) -> dict[str, TrialRun]:
    """Re-run every trial that ended INVALID for a transient execution fault, at most `retry_invalid` times.

    This is the same mechanism as `--resume` (an invalid key is not a completed trial), applied inside one
    run: the re-run appends its row under the same key with the next `attempt` and a directory of its own, so
    the earlier attempt stays in `results.jsonl` and on disk as evidence and `latest_results` scores one trial.
    A trial whose reason is outside `RETRYABLE_INVALID` is never attempted again, and a PASS or FAIL is never
    overwritten: only an INVALID row is re-run. Each round first waits `retry_wait_s`, doubled per round, so an
    outage (`ENVIRONMENT_INTERRUPTION`) has time to clear.
    """
    for round_ in range(opts.retry_invalid):
        again = [
            replace(p, attempt=runs[p.key].result.attempt + 1)
            for p in plans
            if p.key in runs and transient_invalid(runs[p.key].result) and not blocked_by_judge(session.judge_config, p)
        ]
        if not again:
            break
        wait = opts.retry_wait_s * 2**round_
        print(f"retrying {len(again)} transient-invalid trial(s) (round {round_ + 1}) in {wait:g}s", file=sys.stderr)
        await asyncio.sleep(wait)
        retried = await execute_all(
            session, again, opts, retries_left=opts.retry_invalid - round_ - 1, schedule=schedule
        )
        runs = {**runs, **{r.result.key: r for r in retried}}
    return runs


async def execute_all(
    session: Session, todo: Sequence[TrialPlan], opts: RunOptions, *, retries_left: int = 0, schedule: Schedule = local
) -> list[TrialRun]:
    """Run `todo`; `retries_left` is how many more rounds `retry_transient_invalid` will run after this one."""
    plans = {p.key: p for p in todo}
    results_path = opts.out / RESULTS
    finished: dict[str, TrialRun] = {}

    async def one(key: str) -> None:
        plan = plans[key]
        # Let admitted trials finish and persist their evidence; block only new judge-dependent work.
        if blocked_by_judge(session.judge_config, plan):
            return
        if session.live is not None:
            session.live.trial_started(
                key=plan.key, task=plan.task, label=live_label(plan.harness.name, plan.model),
                repeat=plan.repeat, attempt=plan.attempt,
            )  # fmt: skip
        run = await session.trial(plan)
        if session.live is not None and (url := session.live.trace_url(plan.key, plan.attempt)) is not None:
            run = replace(run, result=run.result.model_copy(update={"trace_url": url}))
        row = redact(run.result.model_dump_json(), secret_values())
        if session.live is not None:
            # The row as written, so the feed crosses the same secret-scrubbing boundary as results.jsonl. The trace
            # is finished before the row is durable: a resume skips a written row, so it never finishes its trace.
            sent = TrialResult.model_validate_json(row)
            # A transient INVALID with attempts left is run again after the retry wait, so it is not done yet.
            pending = transient_invalid(sent) and retries_left > 0 and not blocked_by_judge(session.judge_config, plan)
            session.live.trial_finished(sent, live_label(sent.harness, sent.model), run.answers, retry_pending=pending)
        with results_path.open("a", encoding="utf-8") as fh:
            fh.write(row + "\n")
        finished[key] = run
        if not opts.quiet:
            r = run.result
            reason = r.invalid_reason or r.na_reason or ""
            print(f"[{len(finished)}/{len(todo)}] {r.task_id} {r.harness} {r.model or '-'} #{r.repeat}: "
                  f"{r.verdict.value} {reason}".rstrip(), file=sys.stderr)  # fmt: skip

    await dispatch(tuple(p.key for p in todo), max(1, opts.concurrency), one, schedule)
    return [finished[key] for key in plans if key in finished]


def run(
    tasks: Sequence[Task],
    harnesses: Sequence[str],
    models: Sequence[str | None],
    opts: RunOptions,
    *,
    schedule: Schedule = local,
) -> Path:
    return run_to_teardown(run_async(tasks, harnesses, models, opts, schedule=schedule))


def invalid_share(results: Sequence[TrialResult]) -> float:
    ran = [r for r in results if r.verdict is not Verdict.NA]
    return sum(r.verdict is Verdict.INVALID for r in ran) / len(ran) if ran else 0.0
