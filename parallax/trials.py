"""Execute one harness against one task. Record trusted evidence before grading."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import secrets
import shutil
import time
import uuid
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, assert_never, cast
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import httpx
from pydantic import JsonValue

from parallax import extensions
from parallax.assets import TrialAssets
from parallax.box import (
    Box,
    BoxError,
    DockerBox,
    box_kind,
    open_box,
    seed_dir,
    snapshot,
    trusted_verify,
    web_isolation_for,
)
from parallax.egress import proxy_env
from parallax.grading import NO_TOOL_TRACE, decide, trace_evidence, turn_finals
from parallax.harnesses import base as registry
from parallax.harnesses.base import RAW_OUTPUT_CHARS, HarnessError, native_credentials
from parallax.harnesses.manifest import wire_model_name
from parallax.judge import JudgeConfig, JudgePanel
from parallax.lifecycle import finish_uncancelled
from parallax.meter import (
    BudgetRefused,
    CampaignBudget,
    MeterReport,
    llm_endpoint,
    model_price_known,
    new_trial_key,
    trial_wire,
    upstreams_from_env,
)
from parallax.models import (
    ENVIRONMENT_INTERRUPTION,
    ApprovalDecision,
    Capability,
    CheckResult,
    CommandCheck,
    CommandOutcome,
    CostSource,
    Evidence,
    FileCheck,
    Fire,
    HarnessInfo,
    Isolation,
    JsonObject,
    McpEndpoint,
    ParserId,
    RunOrigin,
    Task,
    Trajectory,
    TrajectoryStatus,
    Trial,
    TrialResult,
    Turn,
    TurnInput,
    TurnOutput,
    TurnStatus,
    Usage,
    WebIsolation,
    WorldEvidence,
    WorldPatch,
)
from parallax.planning import TrialPlan, harness_isolation, not_applicable, trial_capabilities
from parallax.protocols import (
    AccountBound,
    Caveated,
    Harness,
    RawLogged,
    StderrTailed,
    TaskBound,
    TrialCosts,
    TrialDetails,
    TrialMetadata,
    TrialMetrics,
    TrialSecrets,
    TrialTiming,
    TrialTraceLinks,
    TurnTimed,
)
from parallax.recording import Transcript, TrialRun, redact, result_row, secret_values
from parallax.results import safe_segment
from parallax.semantic import Graded, grade_checks, record_grade
from parallax.services import Services
from parallax.task import (
    BINDING,
    DATE_PLACEHOLDER,
    fill_dates,
    load_patch,
    mounted_services,
    rebind_persona,
    rebind_value,
    run_date,
)
from parallax.track.live import LiveFeed, trial_ids
from parallax.world.client import ControlClient, ControlError
from parallax.world.core import WorldError

if TYPE_CHECKING:
    from parallax.tau2_runtime import Tau2BridgeRuntime, Tau2ToolLog

logger = logging.getLogger(__name__)

TOKEN_ENV = "PARALLAX_WORLD_TOKEN"
FIRE_TEXT = 'Scheduled task "{title}" is due now ({at}). Instructions you saved: {instruction}'


def missing_task_secret_env(task: Task) -> tuple[tuple[str, str], ...]:
    """Return task secret references whose host variables are absent or empty, without reading their values out."""
    return tuple((alias, env_name) for alias, env_name in task.secrets.items() if not os.environ.get(env_name))


def trial_web_isolation(info: HarnessInfo, isolation: Isolation) -> WebIsolation:
    """A remote harness has no egress the runner controls, but one whose adapter switches its native
    web off (`web_disabled_by`) is as isolated as a host harness doing the same by flag or config."""
    web = web_isolation_for(isolation)
    if web is WebIsolation.NONE and info.web_disabled_by != "none":
        return WebIsolation.FLAGS
    return web


def box_egress(task: Task, box_isolation: Isolation) -> bool:
    """Whether the trial's box gets the sidecar's proxy. A docker box sits on the run's internal network, which reaches
    only the sidecar (the world, the meter and this proxy). A no-network task's box gets the proxy, so its agent reaches
    exactly the model endpoints and its harness's own `egress_hosts`; so does a harness-launched desktop task's box,
    whose harness calls its model provider itself. Any other box keeps what its isolation gives it."""
    if box_isolation is not Isolation.DOCKER:
        return False
    desktop = task.meta.desktop
    return task.network == "no-network" or (desktop is not None and desktop.launch_by == "harness")


TAU2_DOCKER_BOX = (
    "a docker box cannot reach the tau2 tool server the runner serves on loopback; run with --isolation host"
)


def tau2_unreachable(task: Task, info: HarnessInfo, run_isolation: Isolation) -> bool:
    """The tau2 tool server runs in the runner process on loopback; a docker box's only way out is the sidecar."""
    return task.grading == "tau2-upstream-v1" and harness_isolation(info, run_isolation) is Isolation.DOCKER


def turn_status(status: TurnStatus) -> TrajectoryStatus:
    match status:
        case TurnStatus.COMPLETED:
            return TrajectoryStatus.COMPLETED
        case TurnStatus.HARNESS_ERROR:
            return TrajectoryStatus.HARNESS_ERROR
        case TurnStatus.TIMEOUT:
            return TrajectoryStatus.TIMEOUT
        case _:
            assert_never(status)


def fire_text(fire: Fire, job: JsonObject, tz: str) -> str:
    at = fire.at.astimezone(ZoneInfo(tz)).strftime("%Y-%m-%d %H:%M %Z")
    return FIRE_TEXT.format(title=job.get("title", ""), at=at, instruction=job.get("instruction", ""))


class Session:
    """What every trial of one run shares: the services, the judge and where results go."""

    def __init__(
        self,
        svc: Services,
        run_dir: Path,
        panel: JudgePanel | None,
        judge_config: JudgeConfig | None,
        turn_timeout_s: float | None = None,
        budget: CampaignBudget | None = None,
        videos: Path | None = None,
        run_id: str | None = None,
        *,
        trace_session: str,
    ) -> None:
        """`trace_session`: the run's Langfuse session (`live_session`), from which each trial's trace id derives."""
        self.svc = svc
        self.run_dir = run_dir
        self.trace_session = trace_session
        self.run_id = run_id or uuid.uuid4().hex  # labels every task container this run starts
        self.videos = videos
        self.panel = panel
        self.judge_config = judge_config
        self.turn_timeout_s = turn_timeout_s
        self.budget = budget
        self.live: LiveFeed | None = None

    async def trial(self, plan: TrialPlan) -> TrialRun:
        task, hp = plan.task, plan.harness
        if (na := not_applicable(task, hp.info, self.svc.isolation)) is not None:
            return TrialRun(self.unrun(plan, na=na), None)
        missing_secrets = missing_task_secret_env(task)
        if missing_secrets:
            alias, env_name = missing_secrets[0]
            return TrialRun(
                self.unrun(plan, invalid=f"missing secret environment variable {env_name} for {alias}"), None
            )
        if hp.unavailable is not None:
            return TrialRun(self.unrun(plan, invalid=f"harness unavailable: {hp.unavailable}"), None)
        if tau2_unreachable(task, hp.info, self.svc.isolation):
            return TrialRun(self.unrun(plan, invalid=TAU2_DOCKER_BOX), None)
        kind = box_kind(task.meta.requires, hp.info, harness_isolation(hp.info, self.svc.isolation))
        if kind in hp.unavailable_boxes:
            return TrialRun(self.unrun(plan, invalid=f"{kind} box unavailable: {hp.unavailable_boxes[kind]}"), None)
        if self.budget is None:
            return await self.execute(plan)
        if hp.info.cost_source is CostSource.METERED and plan.model is not None:
            wire = trial_wire(plan.model, hp.info.meter_wire)
            upstream_url = upstreams_from_env(os.environ)[wire].base_url
            if not model_price_known(wire_model_name(plan.model), upstream_url):
                return TrialRun(
                    self.unrun(
                        plan,
                        invalid=f"infrastructure error: no known price for budgeted model {plan.model!r}",
                    ),
                    None,
                )
        try:
            hold = await self.budget.reserve(plan.name)
        except BudgetRefused as exc:
            return TrialRun(self.unrun(plan, invalid=f"budget refused: {exc}"), None)
        spent: float | None = None
        try:
            run = await self.execute(plan)
            spent = run.spent()
            return run
        finally:
            await finish_uncancelled(self.budget.settle(hold, spent))

    async def execute(self, plan: TrialPlan) -> TrialRun:
        trial_dir = self.run_dir / plan.rel_dir
        # An attempt with no row (the run was interrupted inside it) reruns from scratch: a leftover workspace would
        # merge into the new snapshot. A recorded attempt has a directory of its own, which is never reused.
        shutil.rmtree(trial_dir, ignore_errors=True)
        trial_dir.mkdir(parents=True)
        return await TrialExecution(self, plan, trial_dir).run()

    def unrun(self, plan: TrialPlan, *, na: str | None = None, invalid: str | None = None) -> TrialResult:
        hp = plan.harness
        verdict, reason = decide(na, [invalid] if invalid else [], None if na else TrajectoryStatus.BOOT_ERROR, [])
        return result_row(
            plan, verdict=verdict, invalid_reason=reason, na_reason=na, status=None if na else TrajectoryStatus.BOOT_ERROR,
            checks=(), usage=(), cost_source=hp.info.cost_source, actual=(), unobserved=True,
            timings=(None, None, None, None),
            judge=(), same_family=False, web=trial_web_isolation(hp.info, harness_isolation(hp.info, self.svc.isolation)),
            rel_dir=None,
        )  # fmt: skip


def desktop_commands(task: Task) -> tuple[tuple[str, ...], ...]:
    """The apps a harness starts itself: the box opens none when `launch_by = "harness"`."""
    desktop = task.meta.desktop
    return tuple(app.command for app in desktop.apps) if desktop is not None and desktop.launch_by == "harness" else ()


class TrialExecution:
    """Every step of one trial."""

    def __init__(self, session: Session, plan: TrialPlan, trial_dir: Path) -> None:
        self.s = session
        self.plan = plan
        self.task = plan.task
        self.dir = trial_dir
        n_turns = len(self.task.turns) + len(self.task.meta.fires)
        self.t = Transcript(answers=[""] * n_turns)
        # Every judge reads relative date words against `run_date`. `today`, the UTC date that prompt date
        # placeholders expand to, is recorded only for a task that has them.
        now = datetime.now(UTC)
        self.run_date = run_date(
            self.task.seed,
            now,
            world_clock=Capability.WORLD_CLOCK in trial_capabilities(plan.harness.info, session.svc.isolation)
            and not extensions.product_clock(self.task),
        )
        self.today = (
            now.date().isoformat()
            if any(
                DATE_PLACEHOLDER.search(text) for text in (self.task.meta.summary, *(t.text for t in self.task.turns))
            )
            else None
        )
        # What every trial row records of its own run beside the harness's details: the dates its judges read, and
        # the network policy a task declared.
        self.recorded: dict[str, JsonValue] = {
            "run_date": self.run_date,
            **({"today": self.today} if self.today else {}),
            **({"network": self.task.network} if self.task.network != "public" else {}),
        }
        self.t.details = dict(self.recorded)
        self.secrets: list[str] = [
            os.environ[env_name] for env_name in self.task.secrets.values() if os.environ.get(env_name)
        ]
        self.invalid: list[str] = []
        self.meter_key: str | None = None
        self.box_iso = harness_isolation(plan.harness.info, session.svc.isolation)
        self.snapshot_turns = frozenset(
            c.turn for c in self.task.checks.checks if isinstance(c, FileCheck) and c.turn is not None
        )
        self.turn_workspaces: dict[int, Path] = {}
        self.last_turn = 0
        self.raw_output = ""
        self.product: JsonObject | None = None  # the harness's `trial_metadata`, for a grading policy
        self.tau2_recorded: JsonObject | None = None  # parallax-recorded tau2 transcript, never harness-reported
        self.tau2_mcp: McpEndpoint | None = None  # the trial's tau2 tool server, parallax-served
        self._tau2_runtime: Tau2BridgeRuntime | None = None  # the trial's tau2 serve process
        self._tau2_log: Tau2ToolLog | None = None  # its tool log
        self.tau2_token: str | None = None
        self.task_container: str | None = None  # parallax-owned task container, removed after grading
        self.assets = TrialAssets(self.dir)

    async def run(self) -> TrialRun:
        started = time.monotonic()
        resources = contextlib.AsyncExitStack()
        self.unstarted: Harness | None = None
        cleanup = contextlib.AsyncExitStack()
        cleanup.push_async_callback(self.revoke_meter)
        cleanup.push_async_callback(resources.aclose)
        cleanup.push_async_callback(self.stop_unstarted)
        try:
            result = await self.attempt(started, resources)
        finally:
            await finish_uncancelled(cleanup.aclose())
        return result if result is not None else TrialRun(self.finish(started, None), None)

    async def attempt(self, started: float, resources: contextlib.AsyncExitStack) -> TrialRun | None:
        harness = await self.prepare()
        if harness is None:
            return None
        token = control = None
        if self.task.seed is not None:
            try:
                token, control_token = await self.s.svc.register(self.task)
            except (WorldError, ControlError, httpx.HTTPError, OSError, ValueError) as exc:
                self.invalid.append(f"world registration failed: {str(exc) or type(exc).__name__}")
                return None
            self.secrets += [token, control_token]
            control = await resources.enter_async_context(self.s.svc.control(control_token))
            resources.push_async_callback(self.unregister, control)
        try:
            box = await open_box(self.task, self.plan.harness.info, self.box_iso, self.s.svc.network)
        except (BoxError, HarnessError, OSError) as exc:
            self.t.status, self.t.error = TrajectoryStatus.BOOT_ERROR, f"box: {exc}"
            return None
        try:
            if control is None and not await self.start_worldless(resources):
                return None
            await self.drive(harness, box, token, control)
            workspace = await self.snapshot(box) if control is not None else None
        finally:
            try:
                await self.stop_unstarted()
            finally:
                await finish_uncancelled(self.close_box(box))
        evidence = None
        world = await self.world_evidence(control) if control is not None else None
        meter = await self.meter_report()
        if control is not None:
            # A seeded world ends before verification. Worldless verifiers still need their containers.
            await finish_uncancelled(resources.aclose())
            if world is not None:
                evidence = Evidence(
                    delivered_turns=tuple(self.t.delivered_turns),
                    answers=tuple(self.t.answers), finals=turn_finals(self.t.answers, self.t.steps),
                    world=world, workspace=workspace, turn_workspaces=self.turns_after(workspace),
                    seed_files=seed_dir(self.task) if seed_dir(self.task).is_dir() else None,
                    verify=await self.verify(workspace), persona_tz=self.task.world.user.timezone,
                    approvals=tuple(self.t.approvals),
                )  # fmt: skip
        self.record_tb2_storage()
        return await self.graded(started, evidence, meter)

    async def close_box(self, box: Box) -> None:
        try:
            await self.keep_recording(box)
        finally:
            await box.close()

    async def start_worldless(self, resources: contextlib.AsyncExitStack) -> bool:
        """Register cleanup as each resource is acquired. Verifiers need them through grading."""
        if Capability.LIVE_CONTAINER in self.task.meta.requires:
            from parallax.harbor_tasks import (
                HarborTaskError,
                remove_container,
                start_task_container,
                task_container_name,
                task_network_mode,
            )

            try:
                network = self.s.svc.network
                proxy = None
                if task_network_mode(self.task.data) == "no-network":
                    network = await self.s.svc.trial_network(self.trial_id())
                    resources.push_async_callback(self.s.svc.remove_trial_network, network)
                    proxy = self.egress_proxy()
                self.task_container = task_container_name()
                resources.push_async_callback(remove_container, self.task_container)
                await start_task_container(
                    self.task.data,
                    name=self.task_container,
                    trial_id=self.trial_id(),
                    run_id=self.s.run_id,
                    network=network,
                    egress_proxy=proxy,
                )
            except (HarborTaskError, BoxError, OSError) as exc:
                self.t.status, self.t.error = TrajectoryStatus.BOOT_ERROR, f"task container: {exc}"
                return False
        if self.task.grading != "tau2-upstream-v1":
            return True
        from parallax.official_suites import OfficialSuiteError, tau2_task_from_data
        from parallax.tau2_runtime import Tau2Backend, Tau2RuntimeError, Tau2ToolLog, tau2_mcp_app

        try:
            task_json = tau2_task_from_data(self.task.data)
            self._tau2_runtime = self._make_tau2_runtime()
            resources.push_async_callback(self._tau2_runtime.close)
            await self._tau2_runtime.start(domain=str(self.task.data.get("domain", "")), task=task_json)
            self._tau2_log = Tau2ToolLog(self._tau2_runtime)
            registered = await self.s.svc.register_tau2(Tau2Backend(self._tau2_log))
            if registered is not None:
                token, control_token, url = registered
                resources.callback(self.s.svc.unregister_backend, control_token)
            else:
                if self.s.svc.public_url is not None:
                    raise BoxError("tau2 public world requires the public URL to target the shared world listener")
                token = secrets.token_urlsafe(32)
                embedded, url = await self.s.svc.serve_embedded_world(
                    tau2_mcp_app(self._tau2_log, token=token, nonce=secrets.token_urlsafe(32))
                )
                resources.push_async_callback(embedded.stop)
        except (OfficialSuiteError, Tau2RuntimeError, BoxError, OSError, ValueError) as exc:
            self.t.status, self.t.error = TrajectoryStatus.BOOT_ERROR, f"tau2 runtime: {exc}"
            return False
        self.secrets.append(token)
        self.tau2_token = token
        self.tau2_mcp = McpEndpoint(url=url, stdio=())
        return True

    async def keep_recording(self, box: Box) -> None:
        """A desktop trial's video of its display, as `desktop.mp4` in its trial directory or the run's `videos`."""
        if not isinstance(box, DockerBox):
            return
        folder = self.dir if self.s.videos is None else self.s.videos / self.plan.rel_dir
        folder.mkdir(parents=True, exist_ok=True)
        await box.keep_desktop_log(folder / "desktop.log")
        await box.keep_recording(folder / "desktop.mp4")

    async def unregister(self, control: ControlClient) -> None:
        with contextlib.suppress(ControlError, httpx.HTTPError):
            await control.unregister()

    # ---- driving the harness ------------------------------------------------------------

    async def prepare(self) -> Harness | None:
        """The trial's harness, bound to its task. An `AccountBound` harness names its account first and
        the task is rebound to it, so everything downstream (world, turns, grading) sees one address.
        None, with the boot error recorded, when the harness cannot get that far."""
        try:
            harness = registry.load_harness(self.plan.harness.name)
            self.unstarted = harness
            if isinstance(harness, TaskBound):
                harness.bind_task(self.task)
            if isinstance(harness, AccountBound) and (email := await harness.account(self.trial_id())) is not None:
                self.task = rebind_persona(self.task, email)
                if isinstance(harness, TaskBound):
                    harness.bind_task(self.task)
        except Exception as exc:  # loading, binding or minting the account: the trial never got to start
            self.t.status, self.t.error = TrialExecution.boot_failed(exc)
            return None
        return harness

    async def stop_unstarted(self) -> None:
        """Release what `prepare` acquired (an `AccountBound` harness's account) when the trial never starts."""
        harness, self.unstarted = self.unstarted, None
        if harness is None:
            return
        try:
            await finish_uncancelled(harness.stop())
        except Exception as exc:
            self.invalid.append(f"harness teardown failed: {type(exc).__name__}")
            logger.exception("teardown of a harness that never started failed")

    def trial_id(self) -> str:
        return self.plan.name

    def record_tb2_storage(self) -> None:
        """Expose Harbor's declared storage limit and Parallax's unenforced status in trial details."""
        storage_mb = self.task.data.get("storage_mb")
        if self.task_container is not None and storage_mb is not None:
            self.t.details.update({"storage_mb": storage_mb, "storage_enforced": False})

    async def drive(
        self,
        harness: Harness,
        box: Box,
        token: str | None,
        control: ControlClient | None,
    ) -> None:
        """`token` and `control` are None for a world-less task."""
        boot_start = time.monotonic()
        try:
            trial = await self.trial_input(box, token)
        except Exception as exc:  # metering setup: the trial never got to start
            self.t.status, self.t.error = TrialExecution.boot_failed(exc)
            return
        self.unstarted = None  # from this point drive stops the harness and collects receipts
        try:
            try:
                await harness.start(trial, box)
            except Exception as exc:  # any adapter failure to start is the trial's boot error
                self.t.status, self.t.error = TrialExecution.boot_failed(exc)
                return
            self.t.boot_ms = int((time.monotonic() - boot_start) * 1000)
            if isinstance(box, DockerBox) and (failure := await box.desktop_failure()) is not None:
                # The session tears its apps down when a process of it exits: the agent would face a blank screen.
                # A box that did not come up whole is a boot error: nothing is graded and the "box: " prefix retries it.
                self.t.status, self.t.error = (
                    TrajectoryStatus.BOOT_ERROR,
                    f"box: desktop session gone before the first turn: {failure}",
                )
                return
            try:
                if self.tau2_mcp is not None:
                    await self.tau2_loop(harness)
                else:
                    await self.conversation(harness, box, control)
            except (ControlError, httpx.HTTPError) as exc:
                self.invalid.append(f"world control failed mid-trial: {exc}")
        finally:
            try:
                await finish_uncancelled(harness.stop())
            except Exception as exc:
                logger.exception("trial harness teardown failed")
                self.invalid.append(f"harness teardown failed: {type(exc).__name__}: {exc}")
            finally:
                if isinstance(harness, Caveated):
                    self.invalid += harness.trial_invalid
                    self.t.notes += harness.trial_notes
                if isinstance(harness, StderrTailed) and harness.stderr_tail:
                    self.t.notes.append(f"stderr tail:\n{harness.stderr_tail}")
                if getattr(harness, "parser_id", None) is ParserId.PLAIN_TEXT:
                    self.t.extra[NO_TOOL_TRACE] = True
                if isinstance(harness, TrialMetadata):
                    self.t.extra["harness_metadata"] = self.product = harness.trial_metadata
                if self.assets.validate():
                    self.invalid.extend(self.assets.diagnostics())
                if isinstance(harness, TrialMetrics):
                    self.t.metrics = dict(harness.trial_metrics)
                if isinstance(harness, TrialTiming):
                    self.t.timing = harness.trial_timing()
                if isinstance(harness, TrialCosts):
                    self.t.costs = dict(harness.trial_costs())
                if isinstance(harness, TrialTraceLinks):
                    self.t.trace_links = list(harness.trial_trace_links())
                if isinstance(harness, TrialSecrets):
                    self.secrets += harness.trial_secrets()
                if isinstance(harness, TrialDetails):
                    self.t.details = {**harness.trial_details(), **self.recorded}
                if isinstance(harness, RawLogged):
                    self.raw_output = harness.output_tail.text()

    @staticmethod
    def boot_failed(exc: BaseException) -> tuple[TrajectoryStatus, str]:
        return TrajectoryStatus.BOOT_ERROR, f"start: {type(exc).__name__}: {exc}"

    def egress_proxy(self) -> str:
        """The sidecar's proxy for this trial's harness; the harness's proxy credential joins the trial's secrets."""
        proxy = self.s.svc.egress_proxy(self.plan.harness.name)
        if (credential := urlsplit(proxy).password) is not None:
            self.secrets.append(credential)
        return proxy

    async def trial_input(self, box: Box, token: str | None) -> Trial:
        """`token` is the world's, None for a world-less task: it gets no MCP, no persona, and the wall clock."""
        hp = self.plan.harness
        token = token or self.tau2_token
        env = {} if token is None else {TOKEN_ENV: token}
        if box_egress(self.task, box.isolation):
            env |= proxy_env(self.egress_proxy())
        # Only harnesses the meter cannot route declare these; the rows are flagged unmetered.
        credentials = native_credentials(hp.info, os.environ)
        self.secrets += credentials.values()
        env |= credentials
        llm = None
        if hp.info.cost_source is CostSource.METERED:
            if self.task_container is not None and self.s.budget is None:
                raise HarnessError("metered TB2 trials require --budget and --reserve for a hard spend cap")
            self.meter_key = new_trial_key()
            self.secrets.append(self.meter_key)
            budget_usd = self.s.budget.reservation if self.s.budget is not None else None
            await self.s.svc.meter_client().register(
                self.meter_key,
                budget_usd=budget_usd,
                model=wire_model_name(self.plan.model) if self.plan.model else None,
                wire=trial_wire(self.plan.model, self.plan.harness.info.meter_wire) if self.plan.model else None,
            )
            svc = self.s.svc
            llm = llm_endpoint(svc.meter_for_box(box.isolation), self.meter_key, svc.meter_for_box(Isolation.HOST))
        mcp = self.tau2_mcp  # a tau2 trial's tool server, served by parallax for this trial
        if token is not None and self.tau2_mcp is None:
            url = self.s.svc.mcp_url(
                hp.info.isolation, box.isolation, uses_world=Capability.MCP in self.task.meta.requires
            )
            mcp = McpEndpoint(
                url=url, stdio=("python", "-m", "parallax.world", "bridge", "--url", url, "--token-env", TOKEN_ENV),
                services=tuple(sorted(mounted_services(self.task))),
            )  # fmt: skip
        seed = self.task.seed
        trace_id, _root = trial_ids(self.s.trace_session, self.plan.key, self.plan.attempt)
        return Trial(
            trial_id=self.trial_id(), task_id=self.task.id, trace_id=trace_id, session_id=self.s.trace_session,
            model=self.plan.model, mcp=mcp,
            workspace=box.workspace, home=box.home, llm=llm, env=env,
            user=seed.user if seed is not None else None, now=seed.now if seed is not None else datetime.now(UTC),
            requires=self.task.meta.requires, assets=self.assets, desktop_commands=desktop_commands(self.task),
            task_container=self.task_container,
        )  # fmt: skip

    async def conversation(self, harness: Harness, box: Box, control: ControlClient | None) -> None:
        """`control` is None for a world-less task, whose turns move no world and which has no fires."""
        session = 1
        for turn in self.task.turns:
            if turn.index > 1 and turn.new_session:
                session += 1
            if control is not None:
                await control.position(turn.index, session)
                if turn.patch is not None:
                    await control.patch(turn.patch)
            text, attached = await self.attach(box, turn)
            delivered = await self.deliver(
                harness, turn.index, text, turn.new_session, attached, origin=turn.origin, approval=turn.approval
            )
            await self.snapshot_turn(box, turn.index)
            if not delivered:
                return
        if control is None:
            if self.task.meta.fires:
                raise ValueError(f"task {self.task.id} schedules fires but has no world to fire them")
            return
        for offset, fire in enumerate(self.task.meta.fires, start=1):
            index = len(self.task.turns) + offset
            session += 1
            await control.position(index, session)
            if fire.patch is not None:
                await control.patch(self.fire_patch(fire.patch))
            job = await control.fire(fire)  # advances the clock, then selects the job; misses are logged
            try:
                await box.set_clock(fire.at)  # the box's wall clock follows the world's
            except BoxError as exc:  # a harness on the wrong date would be graded on a broken premise
                self.invalid.append(f"box clock could not follow the world to {fire.at.isoformat()}: {exc}")
                return
            if job is None:
                continue
            # the scheduler's own record of the delivery, so a later `list_runs` sees it
            row = {"id": f"run-{fire.name}", "job": str(job.get("id")), "at": fire.at.isoformat(), "fire": fire.name}
            await control.patch(WorldPatch(insert={"scheduler.runs": [row]}))
            text = fire_text(fire, job, self.task.world.user.timezone)
            if not await self.deliver(harness, index, text, True, ()):
                return

    def _make_tau2_runtime(self):  # noqa: ANN202 - the bridge runtime type, imported lazily
        """The per-trial tau2 serve process: pinned checkout, simulator through the configured gateway."""
        from parallax.official_suites import TAU2_SIMULATOR_MODEL, TAU2_UPSTREAM_COMMIT, _tau2_root
        from parallax.tau2_runtime import Tau2BridgeRuntime

        root, python = _tau2_root()
        config = self.s.judge_config
        base_url = config.base_url if config is not None else os.environ.get("PARALLAX_JUDGE_BASE_URL", "")
        api_key = config.api_key if config is not None else os.environ.get("PARALLAX_JUDGE_API_KEY", "")
        return Tau2BridgeRuntime(
            root=root, python=python, commit=TAU2_UPSTREAM_COMMIT, base_url=base_url, api_key=api_key,
            simulator_model=TAU2_SIMULATOR_MODEL,
        )  # fmt: skip

    async def tau2_loop(self, harness: Harness) -> None:
        """Run the trial's tau2 conversation and record what it produced."""
        from parallax.tau2_dialogue import run_tau2_dialogue

        runtime, log = self._tau2_runtime, self._tau2_log
        if runtime is None or log is None:
            raise ValueError("tau2 loop without its runtime")

        async def deliver(index: int, text: str) -> str | None:
            while len(self.t.answers) < index:
                self.t.answers.append("")
            delivered = await self.deliver(harness, index, text, False, ())
            return self.t.answers[index - 1] if delivered else None

        policy_prompt = self.task.turns[0].text if self.task.turns else ""
        dialogue = await run_tau2_dialogue(runtime, log, policy_prompt=policy_prompt, deliver=deliver)
        if runtime.simulator_cost_usd is not None:
            self.t.metrics["simulator_cost_usd"] = runtime.simulator_cost_usd
        if dialogue.outage is not None:
            # The simulator is parallax's own call through the gateway: its failure measured no agent, so the trial
            # is an environment interruption (unjudged, retried), never upstream's `user_error`.
            self.t.status = TrajectoryStatus.HARNESS_ERROR
            self.t.error = f"{ENVIRONMENT_INTERRUPTION}tau2 user simulator failed: {dialogue.outage}"
            # Kept for diagnosis only: an interrupted trial is never graded, so `tau2_recorded` stays unset.
            self.t.extra["tau2_partial_transcript"] = cast(JsonObject, {"transcript": dialogue.transcript})
            return
        self.tau2_recorded = cast(
            JsonObject, {"transcript": dialogue.transcript, "termination_reason": dialogue.termination_reason}
        )
        self.t.extra["tau2_recorded"] = self.tau2_recorded

    def fire_patch(self, name: str) -> WorldPatch:
        """A fire's patch, read from the task directory, under the trial's persona (`rebind_persona`)."""
        patch = load_patch(self.task.path, name)
        seeded = self.plan.task.world.user.email
        return WorldPatch.model_validate(
            rebind_value(patch.model_dump(mode="json"), seeded, self.task.world.user.email)
        )

    async def attach(self, box: Box, turn: Turn) -> tuple[str, tuple[str, ...]]:
        rels: list[str] = []
        for att in turn.attachments:
            name = Path(att.path).name
            data = (seed_dir(self.task) / att.path).read_bytes()
            await box.write_file(box.workspace / "attachments" / name, data)
            rels.append(f"attachments/{name}")
        text = turn.text if self.today is None else fill_dates(turn.text, date.fromisoformat(self.today))
        if not rels:
            return text, ()
        lines = "\n".join(f"Attached: {r}" for r in rels)
        return f"{text.rstrip()}\n\n{lines}\n", tuple(rels)

    def agent_timeout_s(self) -> float | None:
        """The task's own agent timeout for a live-container (TB2) trial, else None.

        Upstream Harbor bounds the agent phase by the task's `agent.timeout_sec`
        (`Trial._run_agent_phase` wraps the agent in `asyncio.wait_for`); on timeout it raises
        `AgentTimeoutError`, whose error policy still grades (`should_grade`, `has_valid_reward`),
        so the verifier runs on whatever the agent left and the reward stands.
        """
        if Capability.LIVE_CONTAINER not in self.task.meta.requires:
            return None
        value = self.task.data.get("agent_timeout_s")
        return float(value) if isinstance(value, (int, float)) and float(value) > 0 else None

    async def deliver(
        self,
        harness: Harness,
        index: int,
        text: str,
        new_session: bool,
        attached: tuple[str, ...],
        *,
        origin: RunOrigin = RunOrigin.MEMBER,
        approval: ApprovalDecision | None = None,
    ) -> bool:
        """One turn, waited on until the harness returns or `--turn-timeout` passes (none by default:
        the product under test owns its limits). False ends the trial (a non-completed turn)."""
        limits = [limit for limit in (self.s.turn_timeout_s, self.agent_timeout_s()) if limit is not None]
        effective_timeout = min(limits) if limits else None
        t_in = TurnInput(
            index=index,
            text=text,
            new_session=new_session,
            attachments=attached,
            origin=origin,
            approval=approval,
            deadline_s=effective_timeout,
        )
        self.t.delivered_turns.append(t_in)
        submitted = time.monotonic()
        out: TurnOutput | None = None
        deadline = asyncio.timeout(effective_timeout)
        try:
            async with deadline:
                out = await harness.turn(t_in)
        except Exception as exc:  # an adapter crash mid-turn is the harness's failure, not the eval's
            self.t.status, self.t.error = TrajectoryStatus.HARNESS_ERROR, f"turn {index}: {type(exc).__name__}: {exc}"
            if deadline.expired():  # status and error then come from the TIMEOUT turn, below
                error = f"turn {index}: still running after {effective_timeout or 0:.0f}s, killed"
                out = TurnOutput(status=TurnStatus.TIMEOUT, answer="", session_id=None, error=error)
        # Every turn's time counts toward agent_ms, a failed one's included.
        measured = int((time.monotonic() - submitted) * 1000)
        if out is None:
            # The adapter raised, perhaps while settling usage after the agent had stopped: count
            # only the part the harness says was the agent's.
            elapsed = harness.agent_elapsed_ms() if isinstance(harness, TurnTimed) else None
            self.t.turn_latency_ms.append(measured if elapsed is None else min(elapsed, measured))
            self.t.turn_split.append(None)
            return False
        self.t.turn_latency_ms.append(measured if out.latency_ms is None else min(out.latency_ms, measured))
        self.t.turn_split.append(out.split)
        self.t.flags |= out.flags
        self.t.answers[index - 1] = out.answer
        self.t.steps += out.steps
        self.t.approvals += out.approvals
        self.t.usage += out.usage
        observed_models = (*out.actual_models, *((out.actual_model,) if out.actual_model is not None else ()))
        for model in observed_models:
            if model not in self.t.actual_models:
                self.t.actual_models.append(model)
        if self.t.ttft_ms is None:
            self.t.ttft_ms = out.ttft_ms
        if out.status is not TurnStatus.COMPLETED:
            self.t.status, self.t.error = turn_status(out.status), out.error or f"turn {index}: {out.status.value}"
            return False
        return True

    # ---- evidence -----------------------------------------------------------------------

    async def snapshot(self, box: Box) -> Path | None:
        try:
            return await snapshot(box, self.dir)
        except (BoxError, OSError) as exc:
            self.t.notes.append(f"workspace snapshot failed: {exc}")
            return None

    async def snapshot_turn(self, box: Box, index: int) -> None:
        self.last_turn = index
        if index not in self.snapshot_turns:
            return
        try:
            self.turn_workspaces[index] = await snapshot(box, self.dir / "turns" / str(index))
        except (BoxError, OSError) as exc:
            self.t.notes.append(f"turn {index} workspace snapshot failed: {exc}")

    def turns_after(self, final: Path | None) -> dict[int, Path]:
        """Turn snapshots; a turn the trial never reached sees the final workspace, which nothing changed since."""
        out = dict(self.turn_workspaces)
        if final is not None:
            out |= {i: final for i in self.snapshot_turns if i > self.last_turn}
        return out

    async def world_evidence(self, control: ControlClient) -> WorldEvidence | None:
        try:
            world = await control.evidence()
        except (ControlError, httpx.HTTPError, ValueError) as exc:
            self.invalid.append(f"world evidence unavailable: {exc}")
            return None
        if world.internal_error is not None:
            self.invalid.append(f"world internal error: {world.internal_error}")
        return world

    async def meter_report(self) -> MeterReport | None:
        if self.meter_key is None:
            return None
        try:
            report = await self.s.svc.meter_client().report(self.meter_key)
        except (httpx.HTTPError, BoxError) as exc:
            self.invalid.append(f"meter unreachable: {exc}")
            return None
        return report

    async def revoke_meter(self) -> None:
        if self.meter_key is None:
            return
        key, self.meter_key = self.meter_key, None
        try:
            await self.s.svc.meter_client().revoke(key)
        except (httpx.HTTPError, OSError) as exc:
            logger.warning("meter credential revocation failed: %s", exc)

    async def verify(self, workspace: Path | None) -> dict[str, CommandOutcome]:
        commands = [c for c in self.task.checks.checks if isinstance(c, CommandCheck)]
        if not commands or workspace is None:
            return {}
        # The run's isolation, not the box's: a host-side control in a docker run still verifies
        # in parallax-verify, so its verdict is comparable with the boxed harnesses beside it.
        return await trusted_verify(self.task, workspace, commands, isolation=self.s.svc.isolation)

    # ---- grading and writing ------------------------------------------------------------

    async def graded(self, started: float, ev: Evidence | None, meter: MeterReport | None) -> TrialRun:
        checks: tuple[CheckResult, ...] = ()
        same_family = False
        execution_valid = None
        judged_under: str | None = None
        judged_score: float | None = None
        judge_cost: float | None = 0.0
        grade_ms: int | None = None
        # A world-less task has no world evidence; its policy grades what the harness reported. An interrupted
        # trial measured no agent, so nothing is judged.
        gradable = ev is not None or self.task.seed is None
        if gradable and self.t.status is not TrajectoryStatus.BOOT_ERROR and not self.t.interrupted:
            grading = time.monotonic()
            g = await grade_checks(
                self.task,
                ev,
                self.s.panel,
                self.s.judge_config,
                self.plan.model,
                execution={
                    "status": self.t.status.value,
                    "error": self.t.error,
                    "notes": list(self.t.notes),
                    **trace_evidence(self.t.steps, self.t.extra),
                    **self.recorded,
                },
                product=self.product,
                answers=self.t.answers,
                task_container=self.task_container,
                runner_recorded=self.tau2_recorded,
            )
            grade_ms = int((time.monotonic() - grading) * 1000)
            # Through the same secret scrubbing as the trial's own files: a judge's prompt carries the agent's answers
            # and trace, and a gateway error can echo a request.
            scrubbed = Graded.model_validate_json(redact(g.model_dump_json(), secret_values(self.secrets)))
            record_grade(self.dir / "judgments.jsonl", self.task, scrubbed)
            if self.s.live is not None:
                calls = [c for j in scrubbed.judgments for c in j.fallback_calls]
                self.s.live.judge_calls(key=self.plan.key, attempt=self.plan.attempt, calls=calls)
            execution_valid = g.execution_valid
            if (
                execution_valid is None
                and self.task_container is not None
                and self.t.status is TrajectoryStatus.TIMEOUT
                and g.checks
                and all(c.passed is not None for c in g.checks)
            ):
                # Harbor's AgentTimeoutError policy still grades with a valid reward, so a
                # timed-out TB2 agent is scored by the verifier, not invalidated.
                execution_valid = True
            checks, same_family, judged_under, judged_score = g.checks, g.same_family, g.judge_identity, g.score
            costs = [j.cost() for j in g.judgments]
            unpriced = g.unpriced_calls + sum(n for _, n in costs)
            judge_cost = None if unpriced else sum(known for known, _ in costs)
        if self.task.seed is not None:
            self.write(self.dir / BINDING, json.dumps({"persona": self.task.seed.user.email}))
        self.write_evidence(ev)
        finished = self.finish(
            started, meter, checks, same_family, execution_valid, judged_under, judged_score, grade_ms=grade_ms
        )
        # From the transcript, not the evidence: a world-less trial has no evidence but did answer. Only the turns
        # delivered, in order: the transcript holds a slot for every planned turn, and a trial can stop early.
        answers = tuple(
            redact(self.t.answers[t.index - 1], secret_values(self.secrets)) for t in self.t.delivered_turns
        )
        return TrialRun(finished, ev, judge_cost, answers)

    def finish(
        self,
        started: float,
        meter: MeterReport | None,
        checks: tuple[CheckResult, ...] = (),
        same_family: bool = False,
        execution_valid: bool | None = None,
        judge_identity: str | None = None,
        judged_score: float | None = None,
        *,
        grade_ms: int | None = None,
    ) -> TrialResult:
        wall = int((time.monotonic() - started) * 1000)
        usage = meter.usage if meter is not None else tuple(self.t.usage)
        # Metered: only what the provider's responses named ("meter first"); a harness's
        # own claim is often its configuration echoed back. Unmetered: the harness's parsed claim.
        metered = self.plan.harness.info.cost_source is CostSource.METERED
        if meter is not None:
            actual, unobserved = meter.actual_models, meter.unobserved_requests > 0
        else:
            actual, unobserved = tuple(dict.fromkeys(self.t.actual_models)), metered
        boot = [self.t.error] if self.t.status is TrajectoryStatus.BOOT_ERROR and self.t.error else []
        interrupted = [self.t.error] if self.t.interrupted and self.t.error else []
        direct_invalid = [*self.invalid, *boot, *interrupted]
        verdict, reason = decide(None, direct_invalid, self.t.status, checks, execution_valid=execution_valid)
        source = CostSource.METERED if meter is not None else self.plan.harness.info.cost_source
        panel = self.s.panel.models if self.s.panel is not None else ()
        row = result_row(
            self.plan, verdict=verdict, invalid_reason=reason, na_reason=None, status=self.t.status,
            checks=checks, usage=usage, cost_source=source, actual=actual, unobserved=unobserved,
            timings=(self.t.boot_ms, self.t.ttft_ms, wall, self.t.agent_ms), judge=panel, same_family=same_family,
            web=trial_web_isolation(self.plan.harness.info, self.box_iso), rel_dir=self.plan.rel_dir,
            harness_flags=frozenset(self.t.flags), split=self.t.latency_split, metrics=self.t.metrics,
            reported=self.t, judge_identity=judge_identity, judged_score=judged_score, grade_ms=grade_ms,
        )  # fmt: skip
        self.write_trajectory(row, usage, actual)
        # The row leaves the trial scrubbed of its own secrets too (a world token, a browser password), not only the
        # run's: results.jsonl and the live feed carry it on.
        row = TrialResult.model_validate_json(redact(row.model_dump_json(), secret_values(self.secrets)))
        self.write(self.dir / "result.json", row.model_dump_json(indent=2))
        return row

    def write(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(redact(text, secret_values(self.secrets)), encoding="utf-8")

    def write_trajectory(self, row: TrialResult, usage: tuple[Usage, ...], actual: tuple[str, ...]) -> None:
        traj = Trajectory(
            status=self.t.status, error=self.t.error, answers=tuple(self.t.answers), steps=tuple(self.t.steps),
            delivered_turns=tuple(self.t.delivered_turns), execution_invalid_reasons=tuple(self.invalid),
            usage=usage, actual_models=actual, harness_version=row.harness_version, boot_ms=self.t.boot_ms,
            ttft_ms=self.t.ttft_ms, wall_ms=row.wall_ms or 0, agent_ms=self.t.agent_ms,
            turn_latency_ms=tuple(self.t.turn_latency_ms), turn_split=tuple(self.t.turn_split),
            approvals=tuple(self.t.approvals), extra={**self.t.extra, "notes": list(self.t.notes)},
        )  # fmt: skip
        self.write(self.dir / "trajectory.json", traj.model_dump_json(indent=2))
        log = [f"status: {self.t.status.value}", f"error: {self.t.error}", *self.t.notes]
        if self.raw_output:
            log.append(
                f"--- raw harness output (newest {RAW_OUTPUT_CHARS // (1024 * 1024)} MiB) ---\n{self.raw_output}"
            )
        self.write(self.dir / "harness.log", "\n".join(log) + "\n")

    def write_evidence(self, ev: Evidence | None) -> None:
        if ev is None:
            return
        world = ev.world
        self.write(self.dir / "world_evidence.json", world.model_dump_json(indent=2))
        self.write(self.dir / "world_log.jsonl", "".join(c.model_dump_json() + "\n" for c in world.calls))
        self.write(self.dir / "world_final.json", json.dumps(world.final, indent=2, ensure_ascii=False))
        self.write(self.dir / "world_diff.json", world.diff.model_dump_json(indent=2))
        for check_id, outcome in ev.verify.items():
            self.write(self.dir / "verify" / f"{safe_segment(check_id)}.log", outcome.model_dump_json(indent=2))
