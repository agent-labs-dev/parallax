"""Runner over the fixture tasks in host isolation: controls score as designed, resume is keyed by fingerprint."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from parallax import provenance, runner, trials
from parallax import services as world_services
from parallax.box import BoxError
from parallax.grading import decide, turn_finals
from parallax.harnesses import base as registry
from parallax.judge import OPENROUTER_BASE_URL
from parallax.judging import FALLBACK_ATTEMPTS
from parallax.lifecycle import finish_uncancelled
from parallax.models import (
    ApprovalAnswer,
    ApprovalDecision,
    Capability,
    CheckResult,
    CostSource,
    Evidence,
    FailureMode,
    Fire,
    HarnessInfo,
    HarnessKind,
    Isolation,
    RemoteBox,
    RunManifest,
    RunOrigin,
    Task,
    Trajectory,
    TrajectoryStatus,
    Trial,
    TrialFlag,
    TrialResult,
    TurnInput,
    TurnOutput,
    TurnStatus,
    Verdict,
    WebIsolation,
    WorldEvidence,
)
from parallax.planning import NO_NETWORK_NA, HarnessPlan, TrialPlan, only_pairs, trial_capabilities
from parallax.protocols import BoxHandle
from parallax.recording import TrialRun, model_flags, result_row
from parallax.results import latest_results, read_results
from parallax.runner import (
    RunOptions,
    plan_trials,
    probe_tasks,
    retry_transient_invalid,
    run_async,
    start_order,
    transient_invalid,
)
from parallax.semantic import Graded
from parallax.task import discover, load_task
from parallax.track.projection import project
from parallax.track.rows import load_run
from pydantic import BaseModel
from starlette.applications import Starlette

TASKS = Path(__file__).parent / "fixtures" / "tasks"


def saved_evidence(task: Task, trial_dir: Path) -> Evidence:
    """Evidence rebuilt from the files the runner wrote for the trial."""
    traj = Trajectory.model_validate_json((trial_dir / "trajectory.json").read_text())
    return Evidence(
        delivered_turns=traj.delivered_turns, answers=traj.answers, finals=turn_finals(traj.answers, traj.steps),
        world=WorldEvidence.model_validate_json((trial_dir / "world_evidence.json").read_text()),
        workspace=None, turn_workspaces={}, seed_files=None, verify={},
        persona_tz=task.seed.user.timezone, approvals=traj.approvals,
    )  # fmt: skip


def opts(out: Path) -> RunOptions:
    return RunOptions(out=out, isolation=Isolation.HOST, quiet=True, retry_invalid=0)


async def test_unjudged_runs_keep_evidence_without_quality_verdicts(tmp_path: Path) -> None:
    options = opts(tmp_path / "r").model_copy(update={"provenance_extra": {"product.served_commit": "abc123"}})
    run_dir = await run_async(discover([TASKS]), ["oracle", "null-claim", "null-refuse"], [None], options)
    verdicts = {(r.task_id, r.harness): r.verdict for r in read_results(run_dir / "results.jsonl")}
    assert len(verdicts) == 9
    for (task_id, harness), verdict in verdicts.items():
        want = Verdict.INVALID
        assert verdict is want, (task_id, harness)
    recorded = provenance.read(run_dir)
    assert recorded.extra == {"product.served_commit": "abc123"}
    assert set(recorded.task_hashes) == {t.id for t in discover([TASKS])}


@pytest.mark.parametrize(("concurrency", "status"), [(1, 403), (2, 403), (1, 429)])
async def test_judge_daily_cap_stops_queued_trials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], concurrency: int, status: int
) -> None:
    task = discover([TASKS])[0]
    out = tmp_path / "run"
    started: list[int] = []
    requests: list[httpx.Request] = []
    first_done = asyncio.Event()
    third_started = asyncio.Event()
    second_done = asyncio.Event()
    trial = trials.Session.trial

    async def count_start(session: trials.Session, plan: TrialPlan) -> TrialRun:
        started.append(plan.repeat)
        if concurrency == 2:
            if plan.repeat == 1:
                await first_done.wait()
                await third_started.wait()
            if plan.repeat == 2:
                third_started.set()
                await second_done.wait()
        result = await trial(session, plan)
        if plan.repeat == 0:
            first_done.set()
        if plan.repeat == 1:
            second_done.set()
        return result

    def judge(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if first_done.is_set() and (status == 403 or len(requests) <= 2 + FALLBACK_ATTEMPTS):
            message = "Key limit exceeded (daily limit)" if status == 403 else "Upstream rate limit"
            return httpx.Response(status, json={"error": {"message": message}})
        user = json.loads(json.loads(request.content)["messages"][1]["content"])
        items = [{"q": question, "yes": True, "why": "canned protocol reply"} for question in user["questions"]]
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"items": items})}}]})

    monkeypatch.setenv("PARALLAX_JUDGE_BASE_URL", OPENROUTER_BASE_URL)
    monkeypatch.setenv("PARALLAX_JUDGE_API_KEY", "unused")
    monkeypatch.setattr(runner.LiveFeed, "open", lambda *args: None)
    monkeypatch.setattr(trials.Session, "trial", count_start)
    async with httpx.AsyncClient(transport=httpx.MockTransport(judge)) as client:
        monkeypatch.setattr(trials, "grade_checks", partial(trials.grade_checks, client=client))
        options = opts(out).model_copy(update={"judge": ("some/judge",), "repeats": 5, "concurrency": concurrency})
        assert await asyncio.wait_for(run_async([task], ["oracle"], [None], options), 15) == out

    rows = sorted(read_results(out / "results.jsonl"), key=lambda row: row.repeat)
    manifest = RunManifest.model_validate_json((out / "manifest.json").read_text())
    if status == 403:
        assert started == list(range(concurrency + 1))
        assert [row.verdict for row in rows] == [Verdict.PASS] + [Verdict.INVALID] * concurrency
        assert len(requests) == 2 + concurrency
        unstarted = 4 - concurrency
        assert f"{unstarted} trial(s) never started" in capsys.readouterr().err
        assert manifest.judge_stop is not None
        assert manifest.judge_stop.unstarted_trials == unstarted
        assert "Key limit exceeded (daily limit)" in manifest.judge_stop.reason
        (run,) = project(load_run(out), dataset="offline-test").runs
        assert run.metadata["judge_stop"] == manifest.judge_stop.model_dump()
    else:
        assert started == list(range(5))
        assert manifest.judge_stop is None
        assert [row.verdict for row in rows] == [Verdict.PASS, Verdict.INVALID] + [Verdict.PASS] * 3
    assert len(list(out.rglob("judgments.jsonl"))) == len(rows)


async def test_resume_skips_completed_and_rotates_on_fingerprint_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def canned_grade(*args: object, **kwargs: object) -> Graded:
        return Graded(checks=(check(True),), same_family=False)

    monkeypatch.setattr(trials, "grade_checks", canned_grade)  # resume protocol, no model-quality claim
    tasks = [t for t in discover([TASKS]) if t.id == "mini-mail"]
    out = tmp_path / "r"
    await run_async(tasks, ["null-claim"], [None], opts(out))
    await run_async(tasks, ["null-claim"], [None], opts(out))
    assert len(read_results(out / "results.jsonl")) == 1  # the second run found nothing to do

    # The canned judge keeps this resume test offline.
    monkeypatch.setenv("PARALLAX_JUDGE_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("PARALLAX_JUDGE_API_KEY", "unused")
    changed = opts(out).model_copy(update={"judge": ("some/judge",)})  # the judge is part of the key
    await run_async(tasks, ["null-claim"], [None], changed)
    assert len(read_results(out / "results.jsonl.stale")) == 1
    assert len(read_results(out / "results.jsonl")) == 1


def check(passed: bool | None, *, gate: bool = True, advisory: bool = False) -> CheckResult:
    return CheckResult(id="c", kind="state", mode=FailureMode.MISSING_ACTION, gate=gate, advisory=advisory,
                       weight=1.0, passed=passed, detail="")  # fmt: skip


@pytest.mark.parametrize(
    ("na", "invalid", "status", "checks", "want"),
    [
        ("requires memory", ["world internal error"], TrajectoryStatus.COMPLETED, [check(False)], Verdict.NA),
        (None, ["meter unreachable"], TrajectoryStatus.TIMEOUT, [check(False)], Verdict.INVALID),
        (None, [], TrajectoryStatus.COMPLETED, [check(None)], Verdict.INVALID),
        (None, [], TrajectoryStatus.BOOT_ERROR, [], Verdict.INVALID),
        (None, [], TrajectoryStatus.HARNESS_ERROR, [check(True)], Verdict.INVALID),
        (None, [], TrajectoryStatus.TIMEOUT, [check(True)], Verdict.INVALID),
        (None, [], TrajectoryStatus.OVER_BUDGET, [check(True)], Verdict.INVALID),
        (None, [], TrajectoryStatus.COMPLETED, [check(True), check(False)], Verdict.FAIL),
        (None, [], TrajectoryStatus.COMPLETED, [check(True), check(False, gate=False)], Verdict.PASS),
        (None, [], TrajectoryStatus.COMPLETED, [check(True), check(None, advisory=True)], Verdict.PASS),
    ],
)
def test_verdict_precedence(
    na: str | None, invalid: list[str], status: TrajectoryStatus, checks: list[CheckResult], want: Verdict
) -> None:
    assert decide(na, invalid, status, checks)[0] is want


INFO = HarnessInfo(name="h", kind=HarnessKind.OPEN, capabilities=frozenset(Capability), pins_model=True,
                   cost_source=CostSource.METERED, isolation=Isolation.HOST, version_cmd=("h",))  # fmt: skip


async def test_budget_admission_refuses_unpriced_model_before_reserve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    class Budget:
        reservation = 0.1

        def __init__(self) -> None:
            self.reserves = 0

        async def reserve(self, _trial: str) -> None:
            self.reserves += 1
            raise AssertionError("budget.reserve must not be called")

        async def settle(self, _hold: object, _spent: float | None) -> None:
            raise AssertionError("budget.settle must not be called")

    task = load_task(TASKS / "mini-mail")
    for model, upstream, wire_model in (
        ("openai/unpriced", "PARALLAX_UPSTREAM_OPENAI", "unpriced"),
        ("anthropic/unpriced", "PARALLAX_UPSTREAM_ANTHROPIC", "unpriced"),
    ):
        plan = TrialPlan(
            task=task,
            harness=HarnessPlan("h", INFO, "1", "config"),
            model=model,
            repeat=0,
            key=f"mini-mail:h:{model}:0",
        )
        seen: list[tuple[str, str]] = []
        monkeypatch.setenv(upstream, "https://actual-upstream.test/v1")
        monkeypatch.setattr(
            trials,
            "model_price_known",
            lambda requested, url, seen=seen: seen.append((requested, url)) or False,
        )
        session = trials.Session(
            SimpleNamespace(isolation=Isolation.HOST), tmp_path, None, None, budget=Budget(), trace_session="s"
        )
        result = await session.trial(plan)
        assert seen == [(wire_model, "https://actual-upstream.test/v1")]
        assert "no known price" in (result.result.invalid_reason or "")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "wire"),
    [("openai/gpt-4o", "openai"), ("anthropic/claude-sonnet-4-5", "anthropic")],
)
async def test_trial_registration_uses_manifest_wire_model_name(tmp_path: Path, model: str, wire: str) -> None:
    from types import SimpleNamespace

    class Meter:
        def __init__(self) -> None:
            self.kwargs: dict[str, object] = {}

        async def register(self, _key: str, **kwargs: object) -> None:
            self.kwargs = kwargs

    task = load_task(TASKS / "mini-mail")
    info = INFO.model_copy(update={"meter_wire": "model"})
    plan = TrialPlan(
        task=task,
        harness=HarnessPlan("h", info, "1", "config"),
        model=model,
        repeat=0,
        key=f"mini-mail:h:{model}:0",
    )
    meter = Meter()
    svc = SimpleNamespace(
        meter_client=lambda: meter,
        meter_for_box=lambda _isolation: "http://meter",
    )
    execution = object.__new__(trials.TrialExecution)
    execution.s = SimpleNamespace(svc=svc, budget=SimpleNamespace(reservation=0.1), trace_session="s")
    execution.plan = plan
    execution.task = task
    execution.task_container = None
    execution.tau2_token = None
    execution.tau2_mcp = None
    execution.secrets = []
    execution.assets = None
    execution.box_iso = Isolation.HOST
    execution.trial_id = lambda: "trial-1"

    box = SimpleNamespace(isolation=Isolation.HOST, workspace=tmp_path / "workspace", home=tmp_path / "home")
    box.workspace.mkdir()
    box.home.mkdir()
    await execution.trial_input(box, None)
    assert meter.kwargs["model"] == model.partition("/")[2]
    assert meter.kwargs["wire"].value == wire


@pytest.mark.asyncio
async def test_tau2_registration_unhooks_backend_when_public_check_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    from parallax.world.server import WorldServer

    service = world_services.Services(Isolation.HOST, "https://world.test", False, "run")
    service._server = WorldServer()
    service.world_local = "http://127.0.0.1:1234"
    seen: list[str] = []

    async def fail_check(_public: str, _local: str, *, token: str | None, nonce: str | None) -> None:
        assert token is not None and nonce is not None
        seen.append(token)
        raise runner.BoxError("wrong public world")

    monkeypatch.setattr(world_services, "check_public_world", fail_check)
    with pytest.raises(runner.BoxError, match="wrong public world"):
        await service.register_tau2(object())
    assert seen and service._server.backend_for(seen[0]) is None


@pytest.mark.parametrize(
    ("actual", "unobserved", "flags"),
    [
        (("claude-x-20250101",), False, set()),
        ((), False, {TrialFlag.MODEL_UNOBSERVED}),  # no response named a model: the request is not evidence
        (("claude-x",), True, {TrialFlag.MODEL_UNOBSERVED}),  # one response named none: a proxy could swap it
        (("claude-y",), False, {TrialFlag.MODEL_MISMATCH}),
    ],
)
def test_only_response_named_models_confirm_the_model(
    actual: tuple[str, ...], unobserved: bool, flags: set[TrialFlag]
) -> None:
    assert model_flags("anthropic/claude-x", actual, unobserved) == flags


def test_resume_key_changes_with_isolation() -> None:
    tasks = [t for t in discover([TASKS]) if t.id == "mini-mail"]

    def key(isolation: Isolation) -> str:
        hp = HarnessPlan(name="h", info=INFO, version="1", config_hash="c")
        (plan,) = plan_trials(tasks, [hp], ["m/x"], RunOptions(out=Path("unused"), isolation=isolation))
        return plan.key

    assert key(Isolation.HOST) != key(Isolation.DOCKER)


def test_trials_start_longest_first_with_models_side_by_side() -> None:
    """A trial's turns (steps and scheduled fires) set its expected length. The longest start first,
    so they do not set the run's tail; equal tasks keep their plan order."""
    tasks = {t.id: t for t in discover([TASKS])}
    fire = Fire(name="fire-1", at=datetime(2026, 1, 1, tzinfo=UTC), job={})
    scheduled = tasks["mini-mail"].model_copy(
        update={"meta": tasks["mini-mail"].meta.model_copy(update={"id": "mini-fires", "fires": (fire, fire)})}
    )
    hp = HarnessPlan(name="h", info=INFO, version="1", config_hash="c")
    ordered = [tasks["mini-mail"], tasks["mini-repo"], tasks["mini-steps"], scheduled]  # 1, 1, 2 and 3 turns
    plans = plan_trials(ordered, [hp], ["m/flash", "m/ultra"], RunOptions(out=Path("unused"), isolation=Isolation.HOST))

    started = start_order(plans)

    assert [(p.task.id, p.model) for p in started] == [
        ("mini-fires", "m/flash"), ("mini-fires", "m/ultra"),
        ("mini-steps", "m/flash"), ("mini-steps", "m/ultra"),
        ("mini-mail", "m/flash"), ("mini-mail", "m/ultra"),
        ("mini-repo", "m/flash"), ("mini-repo", "m/ultra"),
    ]  # fmt: skip
    assert sorted(p.key for p in started) == sorted(p.key for p in plans)


def test_pairs_keep_only_their_trials_in_planned_order_and_refuse_an_unplanned_pair() -> None:
    tasks = sorted(discover([TASKS]), key=lambda t: t.id)[:2]
    a, b = (t.id for t in tasks)
    hp = HarnessPlan(name="h", info=INFO, version="1", config_hash="c")
    plans = plan_trials(tasks, [hp], ["m/x", "m/y"], RunOptions(out=Path("unused")))
    assert only_pairs(plans, ()) == plans
    kept = only_pairs(plans, [(b, "m/x"), (a, "m/y")])
    assert [(p.task.id, p.model) for p in kept] == [(p.task.id, p.model) for p in plans if p in kept]
    assert {(p.task.id, p.model) for p in kept} == {(b, "m/x"), (a, "m/y")}
    with pytest.raises(ValueError, match=f"{a}=m/z"):
        only_pairs(plans, [(a, "m/z")])


class Crashing:
    """An unmetered harness whose only turn is a harness_error, before or after answering."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.info = INFO.model_copy(update={"name": "crashing", "cost_source": CostSource.NONE})

    async def start(self, trial: Trial, box: BoxHandle) -> None:
        return None

    async def turn(self, t: TurnInput) -> TurnOutput:
        return TurnOutput(status=TurnStatus.HARNESS_ERROR, answer=self.answer, session_id=None, error="boom")

    async def stop(self) -> None:
        return None

    async def version(self, box: BoxHandle) -> str:
        return "1"


@pytest.mark.parametrize(("answer", "want"), [("", Verdict.INVALID), ("Partly done.", Verdict.INVALID)])
async def test_unattributed_harness_error_stays_invalid_regardless_of_activity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: str, want: Verdict
) -> None:
    monkeypatch.setattr(registry, "load_harness", lambda name: Crashing(answer))
    tasks = [t for t in discover([TASKS]) if t.id == "mini-mail"]
    run_dir = await run_async(tasks, ["crashing"], ["m/x"], opts(tmp_path / "r"))
    (row,) = read_results(run_dir / "results.jsonl")
    assert row.verdict is want
    assert TrialFlag.MODEL_UNOBSERVED in row.flags
    assert row.dir is not None
    assert "status: harness_error" in (run_dir / row.dir / "harness.log").read_text()


class Signed(Crashing):
    """A product login: it names its account before the world exists, and the trial runs as that user."""

    def __init__(self) -> None:
        super().__init__("Done.")
        self.order: list[str] = []
        self.user_email: str | None = None

    async def account(self, trial_id: str) -> str | None:
        self.order.append("account")
        return "px-7@product.test"

    async def start(self, trial: Trial, box: BoxHandle) -> None:
        self.order.append("start")
        self.user_email = trial.user.email

    async def turn(self, t: TurnInput) -> TurnOutput:
        return TurnOutput(status=TurnStatus.COMPLETED, answer=self.answer, session_id=None)

    async def stop(self) -> None:
        self.order.append("stop")


async def test_an_account_is_released_when_the_trial_setup_fails_before_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = Signed()
    monkeypatch.setattr(registry, "load_harness", lambda name: harness)

    async def no_meter(*args: object) -> Trial:
        raise RuntimeError("meter registration failed")

    monkeypatch.setattr(trials.TrialExecution, "trial_input", no_meter)
    tasks = [t for t in discover([TASKS]) if t.id == "mini-mail"]
    await run_async(tasks, ["signed"], ["m/x"], opts(tmp_path / "r"))
    assert harness.order[:2] == ["account", "stop"]  # each attempt releases the account it minted
    assert harness.order.count("account") == harness.order.count("stop")


async def test_an_account_bound_harness_runs_the_world_as_its_own_account(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = Signed()
    monkeypatch.setattr(registry, "load_harness", lambda name: harness)
    tasks = [t for t in discover([TASKS]) if t.id == "mini-mail"]
    run_dir = await run_async(tasks, ["signed"], ["m/x"], opts(tmp_path / "r"))
    assert harness.order == ["account", "start", "stop"]
    assert harness.user_email == "px-7@product.test"
    (row,) = read_results(run_dir / "results.jsonl")
    assert row.task_hash == tasks[0].hash
    assert row.dir is not None
    world = WorldEvidence.model_validate_json((run_dir / row.dir / "world_evidence.json").read_text())
    assert {tuple(m["to"]) for m in world.seed_state["mail.messages"].values()} == {("px-7@product.test",)}


async def test_a_seeded_run_regrades_from_its_saved_evidence_as_the_account_it_ran_as(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from parallax.regrade import RegradeError, regrade

    monkeypatch.setattr(registry, "load_harness", lambda name: Signed())
    tasks = [t for t in discover([TASKS]) if t.id == "mini-mail"]
    source = await run_async(tasks, ["signed"], ["m/x"], opts(tmp_path / "r"))
    (row,) = read_results(source / "results.jsonl")
    assert row.dir is not None
    assert json.loads((source / row.dir / "binding.json").read_text()) == {"persona": "px-7@product.test"}

    monkeypatch.setenv("PARALLAX_JUDGE_API_KEY", "t")
    monkeypatch.setenv("PARALLAX_JUDGE_BASE_URL", "https://fake/v1")
    sent: list[str] = []

    def judge(request: httpx.Request) -> httpx.Response:
        sent.append(request.content.decode())
        questions = json.loads(request.content)["messages"][1]["content"]
        asked = json.loads(questions if isinstance(questions, str) else questions[0]["text"])["questions"]
        items = [{"q": q, "why": "seen", "yes": True} for q in asked]
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"items": items})}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(judge)) as client:
        done = await regrade(source, tmp_path / "g", tasks, ["m/judge"], client=client)
    assert (done.regraded, done.kept) == (1, 0)
    assert sent
    assert all("px-7@product.test" in body for body in sent)
    assert not any(tasks[0].seed.user.email in body for body in sent)  # type: ignore[union-attr]

    (source / row.dir / "binding.json").unlink()
    with pytest.raises(RegradeError, match="binding.json"):
        await regrade(source, tmp_path / "g2", tasks, ["m/judge"], client=client)
    assert not (tmp_path / "g2").exists()


async def test_regrade_gives_an_unreached_turn_the_final_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from parallax.models import FailureMode, FileCheck
    from parallax.regrade import saved_evidence as regrade_evidence

    monkeypatch.setattr(registry, "load_harness", lambda name: Signed())
    task = [t for t in discover([TASKS]) if t.id == "mini-mail"][0]
    source = await run_async([task], ["signed"], ["m/x"], opts(tmp_path / "r"))
    (row,) = read_results(source / "results.jsonl")
    assert row.dir is not None
    trial = source / row.dir
    (trial / "workspace").mkdir(exist_ok=True)
    (trial / "turns" / "1" / "workspace").mkdir(parents=True)
    scoped = [FileCheck(kind="file", id=f"t{n}", mode=FailureMode.MISSING_ACTION, path="x", turn=n) for n in (1, 2)]
    task = task.model_copy(update={"checks": task.checks.model_copy(update={"checks": tuple(scoped)})})
    traj = Trajectory.model_validate_json((trial / "trajectory.json").read_text())
    ev = regrade_evidence(task, trial, traj)
    assert ev.turn_workspaces == {1: trial / "turns" / "1" / "workspace", 2: trial / "workspace"}


class Raising(Crashing):
    async def turn(self, t: TurnInput) -> TurnOutput:
        raise RuntimeError("adapter bug")


async def test_a_turn_whose_adapter_raised_still_counts_toward_agent_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(registry, "load_harness", lambda name: Raising(""))
    tasks = [t for t in discover([TASKS]) if t.id == "mini-mail"]
    run_dir = await run_async(tasks, ["crashing"], ["m/x"], opts(tmp_path / "r"))
    (row,) = read_results(run_dir / "results.jsonl")
    assert row.agent_ms is not None


class Hanging(Crashing):
    async def turn(self, t: TurnInput) -> TurnOutput:
        await asyncio.sleep(60)
        raise AssertionError("the turn deadline should have cancelled this")


async def test_a_turn_past_the_turn_timeout_ends_the_trial_as_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Enforced by the runner, so a plugin harness that never returns is bounded too.
    monkeypatch.setattr(registry, "load_harness", lambda name: Hanging(""))
    tasks = [t for t in discover([TASKS]) if t.id == "mini-mail"]
    options = opts(tmp_path / "r").model_copy(update={"turn_timeout_s": 0.5})
    started = time.monotonic()
    run_dir = await asyncio.wait_for(run_async(tasks, ["crashing"], ["m/x"], options), 30)
    (row,) = read_results(run_dir / "results.jsonl")
    assert time.monotonic() - started < 30
    assert row.status is TrajectoryStatus.TIMEOUT


async def test_a_pinned_world_port_is_served_and_a_taken_one_is_an_environment_error() -> None:
    async with world_services.services(Isolation.REMOTE, None, False, "port-test", world_port=0) as probe:
        port = int(probe.world_local.rsplit(":", 1)[1])
    async with world_services.services(Isolation.REMOTE, None, False, "port-test", world_port=port) as svc:
        assert svc.world_local == f"http://127.0.0.1:{port}"
        with pytest.raises(BoxError, match=f"{port}.*taken"):
            async with world_services.services(Isolation.REMOTE, None, False, "port-test-2", world_port=port):
                pass


async def test_a_world_public_url_must_reach_the_runs_world(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tunnel routed elsewhere (here, a server that answers 404 to everything) fails the run at start."""
    monkeypatch.setattr(world_services, "PUBLIC_WORLD_WAIT_S", 0.0)
    elsewhere = await world_services.serve_embedded(Starlette(), "127.0.0.1")
    try:
        with pytest.raises(BoxError, match="does not reach this run's world server.*HTTP 404"):
            async with world_services.services(
                Isolation.REMOTE, f"http://127.0.0.1:{elsewhere.port}", False, "public-test"
            ):
                pass
    finally:
        await elsewhere.stop()
    async with world_services.services(Isolation.REMOTE, None, False, "public-probe", world_port=0) as probe:
        port = int(probe.world_local.rsplit(":", 1)[1])
    async with world_services.services(
        Isolation.REMOTE, f"http://127.0.0.1:{port}/", False, "public-ok", world_port=port
    ):
        pass


async def test_harness_cleanup_outlives_a_cancelled_trial() -> None:
    """SIGINT cancels the trial mid-`stop`: the stop still runs to its end, and the cancel still lands."""
    stopping, released, done = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def stop() -> None:
        stopping.set()
        await released.wait()
        done.set()

    trial = asyncio.create_task(finish_uncancelled(stop()))
    await stopping.wait()
    trial.cancel()
    await asyncio.sleep(0)
    trial.cancel()  # a second Ctrl-C
    await asyncio.sleep(0)
    assert not trial.done()
    released.set()
    with pytest.raises(asyncio.CancelledError):
        await trial
    assert done.is_set()


@pytest.mark.parametrize(("remote_box", "kinds"), [(RemoteBox.DEVICE, 1), (RemoteBox.HOST, 1)])
def test_a_harness_is_probed_once_in_the_one_box_kind_its_trials_use(remote_box: RemoteBox, kinds: int) -> None:
    info = HarnessInfo(
        name="remote", kind=next(iter(HarnessKind)), capabilities=frozenset(), pins_model=True,
        cost_source=CostSource.HARNESS, isolation=Isolation.REMOTE, remote_box=remote_box,
    )  # fmt: skip
    probed = probe_tasks(discover([TASKS]), info, Isolation.REMOTE)
    assert len(probed) == kinds


async def test_delivered_scheduled_prompt_survives_saved_evidence(tmp_path):
    from parallax.semantic import evidence_state
    from parallax.task import load_task

    task = load_task(Path("tasks/core/schedule-one-off-reminder"))
    out = await run_async([task], ["oracle"], [None], opts(tmp_path / "run"))
    row = read_results(out / "results.jsonl")[0]
    ev = saved_evidence(task, out / row.dir)
    assert len(ev.delivered_turns) == len(task.turns) + len(task.meta.fires)
    fire = ev.delivered_turns[-1]
    assert fire.text.startswith('Scheduled task "') and "Instructions you saved:" in fire.text
    assert evidence_state(task, ev)["evidence"]["delivered_turns"][-1]["text"] == fire.text


# A remote product whose trials each get a device box, as a plugin harness declares it.
DEVICE_INFO = HarnessInfo(
    name="device-product",
    kind=HarnessKind.PRODUCT,
    capabilities=frozenset({Capability.MCP, Capability.WORKSPACE, Capability.DESKTOP}),
    pins_model=False,
    cost_source=CostSource.HARNESS,
    isolation=Isolation.REMOTE,
    version_cmd=("product", "--version"),
    remote_box=RemoteBox.DEVICE,
)


def test_device_harness_probes_the_desktop_image_separately() -> None:
    from parallax.task import load_task

    tasks = discover([TASKS])
    tasks.append(load_task(Path("tasks/core/files-desktop-fill-expense-form")))
    probed = probe_tasks(tasks, DEVICE_INFO, Isolation.REMOTE)
    assert len(probed) == 2
    assert sum(Capability.DESKTOP in task.meta.requires for task in probed.values()) == 1


async def test_a_failed_desktop_probe_voids_only_desktop_trials(monkeypatch: pytest.MonkeyPatch) -> None:
    from parallax.box import BoxKind
    from parallax.task import load_task

    class Probed:
        info = DEVICE_INFO

        async def version(self, box: object) -> str:
            return "1"

    class Closing:
        async def close(self) -> None:
            return None

    async def open_box(task, *args):
        if Capability.DESKTOP in task.meta.requires:
            raise BoxError("desktop image is amd64-only")
        return Closing()

    monkeypatch.setattr(registry, "load_harness", lambda _: Probed())
    monkeypatch.setattr(runner, "open_box", open_box)
    tasks = [*discover([TASKS]), load_task(Path("tasks/core/files-desktop-fill-expense-form"))]
    hp = await runner.plan_harness("device-product", tasks, Isolation.REMOTE, None)
    assert hp.unavailable is None
    assert hp.version == "1"
    assert dict(hp.unavailable_boxes) == {BoxKind.DESKTOP: "desktop image is amd64-only"}


async def test_missing_desktop_capability_is_na_even_when_harness_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from parallax.task import load_task

    info = INFO.model_copy(update={"capabilities": INFO.capabilities - {Capability.DESKTOP}})

    async def unavailable(*args, **kwargs):
        return HarnessPlan(name="h", info=info, version=None, config_hash="c", unavailable="not installed")

    monkeypatch.setattr(runner, "plan_harness", unavailable)
    harness = Crashing("")
    harness.info = info
    monkeypatch.setattr(registry, "load_harness", lambda _: harness)
    task = load_task(Path("tasks/core/files-desktop-fill-expense-form"))
    out = await run_async([task], ["h"], ["m/x"], opts(tmp_path / "run"))
    [row] = read_results(out / "results.jsonl")
    assert row.verdict is Verdict.NA
    assert row.na_reason == "requires desktop"


@pytest.mark.parametrize(
    "info",
    [
        INFO.model_copy(update={"isolation": Isolation.HOST}),  # a host agent has the machine's network
        # A remote product's agent keeps its own cloud's web tools, whatever its box.
        INFO.model_copy(update={"isolation": Isolation.REMOTE, "remote_box": RemoteBox.HOST}),
    ],
)
async def test_a_no_network_task_is_na_unless_the_agent_is_in_a_docker_box(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, info: HarnessInfo
) -> None:
    harness = Crashing("")
    harness.info = info
    monkeypatch.setattr(registry, "load_harness", lambda _: harness)
    task = load_task(Path("tasks/core/schedule-one-off-reminder")).model_copy(update={"network": "no-network"})
    out = await run_async([task], ["h"], ["m/x"], opts(tmp_path / "run"))
    [row] = read_results(out / "results.jsonl")
    assert row.verdict is Verdict.NA
    assert row.na_reason == NO_NETWORK_NA


async def test_a_no_network_task_still_runs_its_validity_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    info = INFO.model_copy(update={"isolation": Isolation.HOST, "kind": HarnessKind.CONTROL})
    harness = Crashing("")
    harness.info = info
    monkeypatch.setattr(registry, "load_harness", lambda _: harness)
    task = load_task(Path("tasks/core/schedule-one-off-reminder")).model_copy(update={"network": "no-network"})
    out = await run_async([task], ["h"], ["m/x"], opts(tmp_path / "run"))
    [row] = read_results(out / "results.jsonl")
    assert row.na_reason != NO_NETWORK_NA


def test_task_toml_network_reaches_the_task_and_the_trial_details(tmp_path: Path) -> None:
    root = tmp_path / "schedule-one-off-reminder"
    shutil.copytree(Path("tasks/core/schedule-one-off-reminder"), root)
    toml = root / "task.toml"
    toml.write_text(toml.read_text() + '\n[environment]\nnetwork = "no-network"\n')
    task = load_task(root)
    assert task.network == "no-network"
    execution = trial_execution(task, DOCKER_INFO, Isolation.DOCKER, tmp_path / "trial")
    assert execution.t.details["network"] == "no-network"
    public = trial_execution(
        load_task(Path("tasks/core/schedule-one-off-reminder")), DOCKER_INFO, Isolation.DOCKER, tmp_path / "public"
    )
    assert "network" not in public.t.details


@pytest.mark.parametrize("network", ["public", "no-network"])
async def test_a_no_network_docker_box_gets_its_harness_scoped_proxy_and_a_public_one_none(
    tmp_path: Path, network: str
) -> None:
    from parallax.egress import proxy_env, scoped_proxy

    task = load_task(Path("tasks/core/schedule-one-off-reminder")).model_copy(update={"network": network})
    info = DOCKER_INFO.model_copy(update={"cost_source": CostSource.HARNESS})
    plan = TrialPlan(task=task, harness=HarnessPlan("h", info, "1", "config"), model="m/x", repeat=0, key="k")
    proxy = scoped_proxy("http://sidecar:7803", "credential-of-h")
    svc = SimpleNamespace(egress_proxy={"h": proxy}.__getitem__)
    execution = object.__new__(trials.TrialExecution)
    execution.s = SimpleNamespace(svc=svc, trace_session="s")
    execution.plan, execution.task, execution.task_container = plan, task, None
    execution.tau2_token = None
    execution.tau2_mcp = None
    execution.assets = None
    execution.secrets = []
    execution.trial_id = lambda: "trial-1"
    box = SimpleNamespace(isolation=Isolation.DOCKER, workspace=tmp_path / "workspace", home=tmp_path / "home")

    trial = await execution.trial_input(box, None)  # ty: ignore[invalid-argument-type]
    proxied = {name: trial.env.get(name) for name in proxy_env(proxy)}
    if network == "no-network":
        assert proxied == proxy_env(proxy)  # the model endpoints and h's own egress_hosts, nothing else
        assert execution.secrets == ["credential-of-h"]  # redacted from everything the trial writes
    else:
        assert set(proxied.values()) == {None}  # the internal network alone: the sidecar's world and meter
        assert execution.secrets == []


def trial_execution(task: Task, info: HarnessInfo, isolation: Isolation, trial_dir: Path) -> trials.TrialExecution:
    plan = TrialPlan(task=task, harness=HarnessPlan("h", info, "1", "config"), model="m/x", repeat=0, key="k")
    session = SimpleNamespace(svc=SimpleNamespace(isolation=isolation))
    return trials.TrialExecution(session, plan, trial_dir)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("declared", [False, True])
def test_a_remote_harness_run_date_is_the_world_clock_only_when_it_declares_world_clock(
    tmp_path: Path, declared: bool
) -> None:
    from zoneinfo import ZoneInfo

    caps = INFO.capabilities if declared else INFO.capabilities - {Capability.WORLD_CLOCK}
    remote = INFO.model_copy(update={"isolation": Isolation.REMOTE, "capabilities": caps})
    task = load_task(Path("tasks/core/schedule-one-off-reminder"))
    assert task.seed is not None
    zone = ZoneInfo(task.seed.user.timezone)
    seed_local, wall_local = task.seed.now.astimezone(zone), datetime.now(UTC).astimezone(zone)
    assert seed_local.date() != wall_local.date()  # the test tells the two clocks apart
    local = seed_local if declared else wall_local
    execution = trial_execution(task, remote, Isolation.DOCKER, tmp_path / "trial")
    assert execution.run_date == f"{local:%A} {local.date().isoformat()}"


@pytest.mark.parametrize("product_clock", [False, True])
def test_a_product_clock_task_is_judged_on_the_wall_date_on_a_world_clock_harness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, product_clock: bool
) -> None:
    from zoneinfo import ZoneInfo

    from parallax import extensions

    extension = extensions.TaskExtension("product", BaseModel, product_clock=product_clock)
    monkeypatch.setattr(extensions, "task_extensions", lambda: {"product": extension})
    remote = INFO.model_copy(
        update={"isolation": Isolation.REMOTE, "capabilities": INFO.capabilities | {Capability.WORLD_CLOCK}}
    )
    loaded = load_task(Path("tasks/core/schedule-one-off-reminder"))
    assert loaded.seed is not None
    task = loaded.model_copy(update={"extensions": {"product": {}}})
    zone = ZoneInfo(loaded.seed.user.timezone)
    local = (datetime.now(UTC) if product_clock else loaded.seed.now).astimezone(zone)
    execution = trial_execution(task, remote, Isolation.DOCKER, tmp_path / "trial")
    assert execution.run_date == f"{local:%A} {local.date().isoformat()}"


async def test_each_run_names_its_sidecar_by_a_fresh_id_not_its_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    named: list[str] = []
    real = runner.services

    def spy(isolation: Isolation, public_url: str | None, need_meter: bool, run_id: str, *args: object):
        named.append(run_id)
        return real(isolation, public_url, need_meter, run_id, *args)  # ty: ignore[invalid-argument-type]

    harness = Crashing("")
    harness.info = INFO.model_copy(update={"isolation": Isolation.HOST})
    monkeypatch.setattr(registry, "load_harness", lambda _: harness)
    monkeypatch.setattr(runner, "services", spy)
    task = load_task(Path("tasks/core/schedule-one-off-reminder")).model_copy(update={"network": "no-network"})
    for parent in ("a", "b"):
        await run_async([task], ["h"], ["m/x"], opts(tmp_path / parent / "run"))
    assert len(set(named)) == 2 and "run" not in named


class Approving(Crashing):
    """Answers every turn and reports the approval card a job step raised, as a product harness does."""

    def __init__(self) -> None:
        super().__init__("Done.")
        self.info = INFO.model_copy(
            update={"name": "approving", "cost_source": CostSource.NONE, "capabilities": frozenset(Capability)}
        )
        self.delivered: list[TurnInput] = []

    async def turn(self, t: TurnInput) -> TurnOutput:
        self.delivered.append(t)
        approvals = () if t.approval is None else (ApprovalAnswer(turn=t.index, request="run it", decision=t.approval),)
        return TurnOutput(status=TurnStatus.COMPLETED, answer="Done.", session_id=None, approvals=approvals)


async def test_a_job_step_reaches_the_harness_and_its_cards_become_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "tasks" / "mini-steps"
    shutil.copytree(TASKS / "mini-steps", root)
    toml = root / "task.toml"
    toml.write_text(
        toml.read_text()
        .replace('["mcp", "multi_turn"]', '["mcp", "multi_turn", "unattended"]')
        .replace('patch = "sam-joins"', 'patch = "sam-joins"\nsession = "new"\norigin = "job"\napproval = "deny"')
    )
    task = load_task(root)
    harness = Approving()
    monkeypatch.setattr(registry, "load_harness", lambda name: harness)
    run_dir = await run_async([task], ["approving"], ["m/x"], opts(tmp_path / "r"))
    assert [(t.origin, t.approval) for t in harness.delivered] == [
        (RunOrigin.MEMBER, None),
        (RunOrigin.JOB, ApprovalDecision.DENY),
    ]
    (row,) = read_results(run_dir / "results.jsonl")
    assert row.dir is not None
    ev = saved_evidence(task, run_dir / row.dir)
    assert ev.approvals == (ApprovalAnswer(turn=2, request="run it", decision=ApprovalDecision.DENY),)
    assert ev.delivered_turns[1].origin is RunOrigin.JOB
    # A job task shows its card count to the judges even when it is zero.
    from parallax.semantic import evidence_state

    assert evidence_state(task, ev.model_copy(update={"approvals": ()}))["evidence"]["approvals"] == []


async def test_a_trial_that_stops_early_sends_only_the_turns_it_delivered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A two-turn task whose first turn fails: the trace's final response is that turn's, not the unplanned second."""
    from tests.core.test_live import PROJECT, FakeClient

    client = FakeClient()
    monkeypatch.setattr(
        runner.LiveFeed, "open", classmethod(lambda cls, run_id, tracked_id: cls(client, PROJECT, run_id, tracked_id))
    )
    harness = Crashing("Drafted half the reply.")
    monkeypatch.setattr(registry, "load_harness", lambda name: harness)
    tasks = [t for t in discover([TASKS]) if t.id == "mini-steps"]
    await run_async(tasks, ["crashing"], ["m/x"], opts(tmp_path / "r"))
    [root] = client.roots
    assert root.updates["output"]["answers"] == ["Drafted half the reply."]
    assert root.updates["output"]["final_response"] == "Drafted half the reply."


async def test_runner_preserves_each_model_reported_by_a_multi_model_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = ("inference_net:deepseek-v4.1-flash-1017", "openrouter:anthropic/claude-opus-5.5")

    class MultiModel(Crashing):
        async def turn(self, t: TurnInput) -> TurnOutput:
            return TurnOutput(status=TurnStatus.COMPLETED, answer="Done.", session_id=None, actual_models=models)

    monkeypatch.setattr(registry, "load_harness", lambda name: MultiModel(""))
    tasks = [t for t in discover([TASKS]) if t.id == "mini-mail"]
    run_dir = await run_async(tasks, ["crashing"], ["m/x"], opts(tmp_path / "r"))
    (row,) = read_results(run_dir / "results.jsonl")
    assert row.actual_models == models


def _row(tmp_path: Path, verdict: Verdict, reason: str | None) -> TrialResult:
    """One result row for the first fixture task, flattened so a verdict/reason can be asserted on."""
    (plan,) = plan_trials(
        discover([TASKS])[:1],
        [HarnessPlan(name="h", info=INFO, version="1", config_hash="c")],
        ["m/x"],
        RunOptions(out=tmp_path, isolation=Isolation.HOST),
    )
    return result_row(
        plan, verdict=verdict, invalid_reason=reason, na_reason=None, status=TrajectoryStatus.COMPLETED,
        checks=(), usage=(), cost_source=CostSource.METERED, actual=(), unobserved=False,
        timings=(None, None, None, None), judge=(), same_family=False, web=WebIsolation.NONE, rel_dir=None,
    )  # fmt: skip


@pytest.mark.parametrize(
    ("reason", "want"),
    [
        ("world internal error: boom", True),
        ("world registration failed: refused", True),
        ("meter unreachable: connection reset", True),
        ("boot_error", True),
        ("boot_error; start: TimeoutError: connection reset", True),
        ("boot_error; box: sidecar failed to start", True),
        ("boot_error; world registration failed: refused", True),
        ("execution incomplete: timeout; attribution requires semantic judging", True),
        # A site or provider outage the harness reported: waited out and retried.
        ("environment interruption: shop returned 503", True),
        # The desktop session died before the agent's first turn: the agent was never measured.
        ("boot_error; box: desktop session gone before the first turn: desktop session gate: session exited", True),
        # The campaign budget refused the start: another attempt would be refused the same way.
        ("boot_error; budget refused: $0.30 of $0.50 is committed", False),
        # A harness or box the run could not open would fail its probe again.
        ("boot_error; harness unavailable: not installed", False),
        ("docker box unavailable: no image", False),
        # The trial's own world state produced no evidence, so a re-run re-observes the same absence.
        ("mail.sent: 0 rows matched where to~priya (want 1)", False),
        # A judgment of the evidence the attempt produced, not a fault of the attempt.
        ("semantic judge rejected execution validity", False),
        # A second attempt would strand more remote resources than the first.
        ("harness teardown failed: TimeoutError: device still attached", False),
        ("product: teardown failed for the cloud device: 502", False),
    ],
)
def test_a_trial_is_retried_only_for_a_transient_execution_fault(tmp_path: Path, reason: str, want: bool) -> None:
    assert transient_invalid(_row(tmp_path, Verdict.INVALID, reason)) is want


@pytest.mark.parametrize(
    "status", [TrajectoryStatus.HARNESS_ERROR, TrajectoryStatus.TIMEOUT, TrajectoryStatus.OVER_BUDGET]
)
def test_an_undecided_check_on_a_faulted_run_keeps_the_fault_in_the_reason_and_is_retried(
    tmp_path: Path, status: TrajectoryStatus
) -> None:
    undecided = check(None).model_copy(update={"detail": "evidence unavailable: the run ended early"})
    verdict, reason = decide(None, [], status, [undecided])
    assert verdict is Verdict.INVALID
    assert reason is not None
    assert f"execution incomplete: {status.value}" in reason
    row = _row(tmp_path, Verdict.INVALID, reason).model_copy(update={"status": status})
    assert transient_invalid(row) is True
    # The same reason on a run that completed is the judge's finding about its evidence, not an execution fault.
    assert transient_invalid(row.model_copy(update={"status": TrajectoryStatus.COMPLETED})) is False


def test_a_faulted_run_is_not_retried_when_the_harness_could_not_open(tmp_path: Path) -> None:
    row = _row(tmp_path, Verdict.INVALID, "harness unavailable: not installed")
    assert transient_invalid(row.model_copy(update={"status": TrajectoryStatus.HARNESS_ERROR})) is False


def test_a_graded_verdict_is_never_retried(tmp_path: Path) -> None:
    assert not transient_invalid(_row(tmp_path, Verdict.PASS, None))
    assert not transient_invalid(_row(tmp_path, Verdict.FAIL, None))


def test_latest_results_keeps_the_retried_attempt_and_one_row_per_key(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    invalid = _row(tmp_path, Verdict.INVALID, "world internal error: boom")
    passed = invalid.model_copy(update={"verdict": Verdict.PASS, "invalid_reason": None})
    path.write_text(invalid.model_dump_json() + "\n" + passed.model_dump_json() + "\n")

    assert len(read_results(path)) == 2  # both attempts stay on disk as evidence
    (latest,) = latest_results(path)
    assert latest.verdict is Verdict.PASS


async def test_a_transient_invalid_trial_is_re_run_within_the_same_run(tmp_path: Path) -> None:
    task = discover([TASKS])[0]
    (plan,) = plan_trials(
        [task],
        [HarnessPlan(name="h", info=INFO, version="1", config_hash="c")],
        ["m/x"],
        RunOptions(out=tmp_path, isolation=Isolation.HOST),
    )
    transient = _row(tmp_path, Verdict.INVALID, "world internal error: boom")
    retried = transient.model_copy(update={"verdict": Verdict.PASS, "invalid_reason": None})

    class Flaky:
        def __init__(self) -> None:
            self.results = [transient, retried]
            self.calls: list[str] = []
            self.live = None
            self.judge_config = None

        async def trial(self, p: TrialPlan) -> TrialRun:
            self.calls.append(p.key)
            return TrialRun(self.results.pop(0), None)

    session = Flaky()
    opts_ = RunOptions(out=tmp_path, isolation=Isolation.HOST, quiet=True, retry_invalid=1)
    runs = {r.result.key: r for r in await runner.execute_all(session, [plan], opts_)}  # type: ignore[arg-type]
    await retry_transient_invalid(session, [plan], runs, opts_)  # type: ignore[arg-type]

    # One re-run for the transient fault; the permanent one is left as it stands.
    assert session.calls == [plan.key, plan.key]
    rows = read_results(tmp_path / "results.jsonl")
    assert [r.verdict for r in rows] == [Verdict.INVALID, Verdict.PASS]
    assert latest_results(tmp_path / "results.jsonl")[0].verdict is Verdict.PASS


_TEARDOWN_PROBE = """
import asyncio, sys
from parallax.lifecycle import finish_uncancelled, run_to_teardown
async def cleanup():
    await asyncio.sleep(1)
    print("cleanup finished", flush=True)
async def main():
    try:
        print("running", flush=True)
        await asyncio.sleep(30)
    finally:
        await finish_uncancelled(cleanup())
try:
    run_to_teardown(main())
except KeyboardInterrupt:
    sys.exit(130)
"""


def test_a_second_sigint_does_not_cut_teardown_short() -> None:
    # `uv run` forwards its own copy of the terminal's Ctrl-C about 200 ms after the group's, so one
    # keypress arrives twice: plain `asyncio.run` raises on the second and strands the run's network.
    proc = subprocess.Popen([sys.executable, "-c", _TEARDOWN_PROBE], stdout=subprocess.PIPE, text=True)
    assert proc.stdout is not None
    assert proc.stdout.readline().strip() == "running"
    proc.send_signal(signal.SIGINT)
    time.sleep(0.3)
    proc.send_signal(signal.SIGINT)
    out, _ = proc.communicate(timeout=30)
    assert (proc.returncode, out.strip()) == (130, "cleanup finished")


_SIGTERM_PROBE = """
import asyncio, sys
from parallax import interrupts
from parallax.lifecycle import finish_uncancelled, run_to_teardown
async def stop_browsers():
    print("browsers stopped", flush=True)
interrupts.on_interrupt(stop_browsers)
async def cleanup():
    await asyncio.sleep(1)
    print("cleanup finished", flush=True)
async def main():
    try:
        print("running", flush=True)
        await asyncio.sleep(30)
    finally:
        await finish_uncancelled(cleanup())
try:
    run_to_teardown(main())
except KeyboardInterrupt:
    sys.exit(130)
"""


def test_sigterm_runs_the_interrupt_hooks_first_and_then_the_teardown() -> None:
    # A cancelled GitHub Actions job gets SIGINT, then SIGTERM, then SIGKILL within seconds.
    proc = subprocess.Popen([sys.executable, "-c", _SIGTERM_PROBE], stdout=subprocess.PIPE, text=True)
    assert proc.stdout is not None
    assert proc.stdout.readline().strip() == "running"
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=30)
    assert (proc.returncode, out.split()) == (130, ["browsers", "stopped", "cleanup", "finished"])


@pytest.mark.parametrize("remove_retained", [False, True])
async def test_harness_assets_outlive_cleanup_and_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, remove_retained: bool
) -> None:
    from parallax.assets import TrialAssets
    from parallax.track.rows import load_run
    from parallax.track.upload import Evidence as ExportedEvidence
    from parallax.track.upload import seal

    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jG1kAAAAASUVORK5CYII="
    )
    digest = hashlib.sha256(png).hexdigest()
    source = tmp_path / "harness.png"
    references: list[str] = []

    class AssetsHarness(Crashing):
        assets: TrialAssets | None = None

        async def start(self, trial: Trial, box: BoxHandle) -> None:
            self.assets = trial.assets
            assert self.assets is not None
            assert "assets" not in json.loads(trial.model_dump_json())
            source.write_bytes(png)

        async def turn(self, t: TurnInput) -> TurnOutput:
            assert self.assets is not None
            ref = self.assets.register(source.read_bytes(), "image/png", digest=digest)
            assert ref == self.assets.register(source.read_bytes(), "image/png", digest=digest)
            references.append(ref)
            self.trial_metadata = {"request": {"asset_ref": ref, "sha256": digest, "mime": "image/png"}}
            return TurnOutput(status=TurnStatus.COMPLETED, answer="Done.", session_id=None)

        async def stop(self) -> None:
            source.unlink(missing_ok=True)
            if remove_retained and self.assets is not None:
                (self.assets.root / digest).unlink(missing_ok=True)

    monkeypatch.setattr(registry, "load_harness", lambda name: AssetsHarness(""))
    tasks = [t for t in discover([TASKS]) if t.id == "mini-mail"]
    run_dir = await run_async(tasks, ["assets-harness"], ["m/x"], opts(tmp_path / "r"))
    (row,) = read_results(run_dir / "results.jsonl")
    assert not source.exists() and references
    assert row.dir is not None
    trial_dir = run_dir / row.dir
    trajectory = json.loads((trial_dir / "trajectory.json").read_text())
    receipt = trajectory["extra"]["harness_metadata"]["request"]
    assert receipt == {"asset_ref": references[0], "sha256": digest, "mime": "image/png"}
    if remove_retained:
        assert "missing retained asset" in row.invalid_reason
        assert any("missing retained asset" in reason for reason in trajectory["execution_invalid_reasons"])
        return
    assert not trajectory["execution_invalid_reasons"]
    assert (trial_dir / references[0]).read_bytes() == png
    assert len(list((trial_dir / "assets").iterdir())) == 2  # one binary plus its MIME sidecar
    exported = ExportedEvidence(run_dir, seal(run_dir, dataset="ds", note="", meta={}), load_run(run_dir).results)
    (bundle,) = exported.zips.values()
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        held = f"{row.dir}/{references[0]}"
        assert archive.read(held) == png
        assert archive.read(held + ".mime") == b"image/png\n"
        assert hashlib.sha256(archive.read(held)).hexdigest() == receipt["sha256"]
        assert png not in archive.read(f"{row.dir}/trajectory.json")


def test_world_clock_only_where_the_runner_sets_the_clock() -> None:
    agent = INFO.model_copy(update={"capabilities": frozenset({Capability.MCP}), "isolation": Isolation.DOCKER})
    control = agent.model_copy(update={"isolation": Isolation.HOST})
    assert Capability.WORLD_CLOCK in trial_capabilities(agent, Isolation.DOCKER)  # px-clock
    assert Capability.WORLD_CLOCK in trial_capabilities(control, Isolation.DOCKER)  # reads no clock
    assert Capability.WORLD_CLOCK not in trial_capabilities(agent, Isolation.HOST)  # the machine's date


# An open harness that runs in whatever box the run gives it, as claude-code does.
DOCKER_INFO = INFO.model_copy(update={"isolation": Isolation.DOCKER})


@pytest.mark.parametrize(
    ("info", "isolation", "desktop"),
    [
        (DOCKER_INFO, Isolation.DOCKER, True),  # the docker box runs the desktop session
        (DOCKER_INFO, Isolation.HOST, False),  # a host trial has no box to run it in
        (INFO.model_copy(update={"kind": HarnessKind.CONTROL}), Isolation.DOCKER, True),  # writes the evidence itself
    ],
)
def test_desktop_is_a_capability_only_where_the_trial_gets_a_desktop(
    info: HarnessInfo, isolation: Isolation, desktop: bool
) -> None:
    assert (Capability.DESKTOP in trial_capabilities(info, isolation)) is desktop


def test_docker_harness_probes_the_desktop_image_separately() -> None:
    from parallax.box import BoxKind, box_kind

    tasks = [*discover([TASKS]), load_task(Path("tasks/core/files-desktop-fill-expense-form"))]
    probed = probe_tasks(tasks, DOCKER_INFO, Isolation.DOCKER)
    assert {box_kind(task.meta.requires, DOCKER_INFO, Isolation.DOCKER) for task in probed.values()} == {
        BoxKind.HOST,
        BoxKind.DESKTOP,
    }


def test_tau2_refuses_a_docker_box_that_cannot_reach_its_tool_server():
    tau2 = load_task(TASKS / "mini-mail").model_copy(update={"grading": "tau2-upstream-v1"})
    docker = INFO.model_copy(update={"isolation": Isolation.DOCKER})
    remote = INFO.model_copy(update={"isolation": Isolation.REMOTE})

    assert trials.tau2_unreachable(tau2, docker, Isolation.DOCKER)
    assert not trials.tau2_unreachable(tau2, docker, Isolation.HOST)
    assert not trials.tau2_unreachable(tau2, remote, Isolation.DOCKER)  # a device box reaches it as a remote product
    assert not trials.tau2_unreachable(load_task(TASKS / "mini-mail"), docker, Isolation.DOCKER)


def test_the_tracked_run_id_is_the_submitted_one_else_a_resumed_runs_else_the_container_label(tmp_path: Path) -> None:
    assert runner.tracked_run_id(tmp_path, None, "9cc0") == "9cc0"
    first = runner.manifest_for(RunOptions(out=tmp_path), [], [], "s", "eval-42")
    (tmp_path / "manifest.json").write_text(first.model_dump_json())
    assert runner.tracked_run_id(tmp_path, None, "a1b2") == "eval-42"  # a resume keeps the run it continues
    assert runner.tracked_run_id(tmp_path, "cm-main-2045", "a1b2") == "cm-main-2045"


def test_optional_journal_ignores_non_files_and_preserves_validation_errors(tmp_path: Path) -> None:
    from pydantic import ValidationError

    assert read_results(tmp_path) == []
    path = tmp_path / "results.jsonl"
    path.write_text("{}\n")
    with pytest.raises(ValidationError):
        read_results(path)


def test_resume_does_not_skip_a_final_invalid_attempt(tmp_path: Path) -> None:
    row = _row(tmp_path, Verdict.PASS, None)
    invalid = row.model_copy(update={"attempt": 1, "verdict": Verdict.INVALID})
    (tmp_path / "results.jsonl").write_text(row.model_dump_json() + "\n" + invalid.model_dump_json() + "\n")
    assert runner.completed_keys(tmp_path, []) == set()


@pytest.mark.parametrize("phase", ["account", "box", "recording"])
async def test_interruption_releases_trial_resources(
    phase: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import asynccontextmanager

    events = []

    class Harness:
        async def account(self, trial_id: str) -> None:
            if phase == "account":
                raise asyncio.CancelledError

        async def stop(self) -> None:
            events.append("stop")

    class Control:
        async def unregister(self) -> None:
            events.append("unregister")

    @asynccontextmanager
    async def control(token: str):
        yield Control()

    async def register(task: Task) -> tuple[str, str]:
        return "token", "control"

    class Box:
        async def close(self) -> None:
            events.append("close")

    async def open_trial_box(*args: object) -> Box:
        if phase == "box":
            raise asyncio.CancelledError
        return Box()

    async def interrupt(*args: object) -> None:
        raise asyncio.CancelledError

    execution = trial_execution(discover([TASKS])[0], INFO, Isolation.HOST, tmp_path)
    assert execution.task.seed is not None
    execution.s.svc = SimpleNamespace(network=None, control=control, register=register)
    monkeypatch.setattr(registry, "load_harness", lambda _: Harness())
    monkeypatch.setattr(trials, "open_box", open_trial_box)
    monkeypatch.setattr(execution, "keep_recording", interrupt)
    monkeypatch.setattr(execution, "trial_input", interrupt)
    with pytest.raises(asyncio.CancelledError):
        await execution.run()
    expected = {"account": ["stop"], "box": ["stop", "unregister"], "recording": ["stop", "close", "unregister"]}
    assert events == expected[phase]
