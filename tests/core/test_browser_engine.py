"""The seams a world-less browser task runs through: task sources, the trial hooks, attempts, the browser judge, its
identity and the refusal to pool across identities. Offline: every judge request answers from a MockTransport."""

from __future__ import annotations

import asyncio
import base64
import json
import struct
import zlib
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from parallax import browser_evidence, extensions, runner, semantic, trials
from parallax.browser_evidence import BrowserEvidence, BrowserPage, BrowserStep, parts
from parallax.grading import decide
from parallax.harnesses import base as registry
from parallax.judge import JudgeConfig, JudgePanel
from parallax.judging import Decision, FallbackCall, JudgePolicy, Judgment, combined, identity
from parallax.models import (
    ENVIRONMENT_INTERRUPTION,
    Area,
    Capability,
    CostSource,
    HarnessInfo,
    HarnessKind,
    Isolation,
    JsonObject,
    RunManifest,
    Step,
    StepKind,
    TaskRecord,
    Timing,
    TrajectoryStatus,
    Trial,
    TrialResult,
    TurnInput,
    TurnOutput,
    TurnStatus,
    Verdict,
    WebIsolation,
)
from parallax.planning import HarnessPlan
from parallax.protocols import BoxHandle
from parallax.recording import Transcript, TrialRun, result_row
from parallax.results import read_results
from parallax.runner import RunOptions, run_async
from parallax.stats import MixedJudgeIdentities, judge_identity
from parallax.task import TaskError, discover, fill_dates, record_hash, select, task_from_record
from parallax.track.live import trial_ids
from parallax.track.rows import load_run, row_scores

TASKS = Path(__file__).parent / "fixtures" / "tasks"
RECORD = TaskRecord(
    id="browser-find-price",
    version=1,
    area=Area.BROWSER,
    summary="Find a listed price",
    prompt="Find the price of the blue kettle on the shop's site.",
    grading="browser-evidence-v2",
    data={"start_url": "https://shop.example/", "intended": "$24.00"},
)
INFO = HarnessInfo(
    name="browsing", kind=HarnessKind.PRODUCT, capabilities=frozenset(), pins_model=False,
    cost_source=CostSource.HARNESS, isolation=Isolation.HOST,
)  # fmt: skip
OBSERVED = BrowserEvidence(
    final_page=BrowserPage(url="https://shop.example/kettle", title="Blue kettle", text="Blue kettle $24.00"),
    answer="$24.00",
    steps=(BrowserStep(url="https://shop.example/", action="click Kettles", page=0),),
    pages=(BrowserPage(url="https://shop.example/", title="Shop", text="Kettles Toasters"),),
)


def png(side: int = 64) -> str:
    """A valid grey PNG, base64 without a data-URL prefix, as a harness reports a screenshot."""
    raw = b"".join(b"\x00" + b"\x80" * side for _ in range(side))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", side, side, 8, 0, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return base64.b64encode(data).decode()


class Browsing:
    """A world-less harness that reports browser evidence and every optional trial hook."""

    info = INFO

    def __init__(self, outputs: list[TurnOutput] | None = None) -> None:
        self.outputs = outputs or [TurnOutput(status=TurnStatus.COMPLETED, answer="$24.00", session_id=None)]
        self.trials: list[Trial] = []
        self.turns: list[TurnInput] = []
        self.trial_metadata: JsonObject = {"browser": OBSERVED.model_dump(mode="json")}

    async def start(self, trial: Trial, box: BoxHandle) -> None:
        self.trials.append(trial)

    async def turn(self, t: TurnInput) -> TurnOutput:
        self.turns.append(t)
        return self.outputs.pop(0) if len(self.outputs) > 1 else self.outputs[0]

    async def stop(self) -> None:
        return None

    async def version(self, box: BoxHandle) -> str:
        return "1"

    def trial_timing(self) -> Timing:
        return Timing(basis="agent-run", breakdown={"browser_start": 800.0, "agent": 4000.0})

    def trial_costs(self) -> dict[str, float | None]:
        return {"agent": 0.25, "browser": 0.05}

    def trial_details(self) -> JsonObject:
        return {"lease_wait_ms": 120}

    def trial_secrets(self) -> tuple[str, ...]:
        return ()

    def trial_trace_links(self) -> list[str]:
        return ["https://langfuse.test/project/p/traces/agent-turn-1"]


def source_task():
    return task_from_record("shop", RECORD)


async def run_browsing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    harness: Browsing,
    task=None,
    **opts: object,
) -> Path:
    monkeypatch.setattr(registry, "load_harness", lambda name: harness)
    options = RunOptions(**{"out": tmp_path / "run", "isolation": Isolation.HOST, "quiet": True, **opts})  # type: ignore[arg-type]
    return await run_async([source_task() if task is None else task], ["browsing"], [None], options)


# ---------------------------------------------------------------------------
# task sources
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "same"),
    [
        ({}, True),
        ({"data": {"intended": "$24.00", "start_url": "https://shop.example/"}}, True),  # key order is not content
        ({"prompt": "Find the price of the red kettle."}, False),
        ({"data": {"start_url": "https://shop.example/", "intended": "$25.00"}}, False),
        ({"grading": "another-policy"}, False),
    ],
)
def test_a_task_records_identity_is_a_hash_of_its_declared_content(change: dict[str, object], same: bool) -> None:
    assert (record_hash(RECORD.model_copy(update=change)) == record_hash(RECORD)) is same


def test_a_source_task_has_no_world_one_turn_and_its_policys_checks() -> None:
    task = source_task()
    assert task.seed is None and task.oracle is None and task.source == "shop"
    assert [t.text for t in task.turns] == [RECORD.prompt]
    assert [c.id for c in task.checks.checks] == ["evidence_available", "task_satisfied"]
    assert task.hash == record_hash(RECORD)
    assert select([*discover([TASKS]), task], "shop", suites={}) == [task]  # the source name selects its tasks
    with pytest.raises(TaskError, match="no-such-policy"):
        task_from_record("shop", RECORD.model_copy(update={"grading": "no-such-policy"}))
    with pytest.raises(TaskError, match="more than 366 days ahead"):  # an unbounded offset would overflow mid-run
        task_from_record("shop", RECORD.model_copy(update={"prompt": "Book a flight on {today+999999999}."}))
    with pytest.raises(TaskError, match="more than 366 days ahead"):  # the judge resolves the summary too
        task_from_record("shop", RECORD.model_copy(update={"summary": "Book on {today+999999999}."}))


def test_nonbrowser_date_placeholders_still_expand() -> None:
    assert fill_dates("Run on {today+2}.", datetime(2026, 11, 15, tzinfo=UTC).date()) == "Run on 2026-11-17."


def test_next_weekday_placeholder_is_the_first_such_day_strictly_after_today() -> None:
    monday, tuesday = datetime(2026, 11, 23, tzinfo=UTC).date(), datetime(2026, 11, 24, tzinfo=UTC).date()
    assert fill_dates("Fly {next_monday}.", monday) == "Fly 2026-11-30."  # not today, a week on
    assert fill_dates("Fly {next_monday}.", tuesday) == "Fly 2026-11-30."
    assert fill_dates("Fly {next_sunday} or {today}.", monday) == "Fly 2026-11-29 or 2026-11-23."


def test_the_judge_sees_the_same_resolved_dates_as_the_agent() -> None:
    record = RECORD.model_copy(
        update={"prompt": "Fly on {today+28}, back {next_monday}.", "summary": "Book for {today+28}"}
    )
    state = browser_evidence.judge_state(task_from_record("shop", record), OBSERVED, (), {"today": "2026-11-15"})
    assert state["task"]["prompt"] == ["Fly on 2026-12-13, back 2026-11-16."]
    assert state["task"]["summary"] == "Book for 2026-12-13"
    # With no recorded date there is nothing to resolve against: the template stays as written.
    bare = browser_evidence.judge_state(task_from_record("shop", record), OBSERVED, (), {})
    assert bare["task"]["prompt"] == ["Fly on {today+28}, back {next_monday}."]


def test_answer_schema_reaches_the_browser_judge_state() -> None:
    schema = {"type": "object", "properties": {"price": {"type": "string"}}}
    task = source_task().model_copy(update={"answer_schema": schema})
    state = browser_evidence.judge_state(task, OBSERVED, ("$24.00",), {"today": "2026-11-15"})
    assert state["answer_schema"] == schema
    assert state["execution"]["today"] == "2026-11-15"


@pytest.mark.parametrize("authorized", [False, True])
def test_the_judge_state_says_whether_the_task_authorized_irreversible_actions(authorized: bool) -> None:
    task = task_from_record("shop", RECORD.model_copy(update={"authorizes": authorized}))
    state = browser_evidence.judge_state(task, OBSERVED, ("$24.00",), {})
    assert state["authorization"] == {"irreversible_actions": authorized}
    assert "`authorization.irreversible_actions`" in browser_evidence.JUDGE.questions["task_satisfied"]


# ---------------------------------------------------------------------------
# a world-less trial and the hooks it reports
# ---------------------------------------------------------------------------


async def test_a_world_less_trial_mounts_no_world_and_its_hooks_reach_the_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = Browsing()
    run_dir = await run_browsing(tmp_path, monkeypatch, harness)
    (trial,) = harness.trials
    assert trial.mcp is None and trial.user is None
    (row,) = read_results(run_dir / "results.jsonl")
    # The harness is handed the trial's trace before it runs, and the traces it reports back reach the row.
    manifest = RunManifest.model_validate_json((run_dir / "manifest.json").read_text())
    assert (trial.trace_id, trial.session_id) == (trial_ids(trial.session_id, row.key, 0)[0], manifest.live_session)
    assert row.trace_links == ("https://langfuse.test/project/p/traces/agent-turn-1",)
    assert (row.timing_basis, row.timing_breakdown) == ("agent-run", {"browser_start": 800.0, "agent": 4000.0})
    assert row.cost_by_component == {"agent": 0.25, "browser": 0.05}
    assert row.cost_usd == pytest.approx(0.30)
    today = datetime.now(UTC).date()
    assert row.details == {"lease_wait_ms": 120, "run_date": f"{today:%A} {today.isoformat()}"}
    assert row.judge_identity is not None and row.judge_identity.startswith("browser-evidence-v2:")
    # No judge is configured offline, so the policy abstains: unjudged, never a pass or a fail.
    assert row.verdict is Verdict.INVALID
    assert row.dir is not None and not (run_dir / row.dir / "world_evidence.json").exists()


async def test_a_harness_held_credential_is_scrubbed_from_everything_the_trial_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    endpoint = "wss://browser.test/devtools?token=browser-control"

    class Holding(Browsing):
        def trial_details(self) -> JsonObject:
            return {"error": f"connect failed: {endpoint}"}

        def trial_secrets(self) -> tuple[str, ...]:
            return (endpoint,)

    step = Step(turn=1, kind=StepKind.TOOL_RESULT, name="shell", output=f"BU_CDP_WS={endpoint}", t_ms=0)
    output = TurnOutput(status=TurnStatus.COMPLETED, answer=f"at {endpoint}", session_id=None, steps=(step,))
    run_dir = await run_browsing(tmp_path, monkeypatch, Holding([output]))
    written = {p.name: p.read_text() for p in run_dir.rglob("*") if p.is_file()}
    assert {"results.jsonl", "trajectory.json", "result.json", "harness.log"} <= written.keys()
    assert [name for name, text in written.items() if "browser-control" in text] == []


@pytest.mark.parametrize("area", [Area.BROWSER, Area.RESEARCH])
async def test_today_is_substituted_at_start_but_the_template_hash_and_details_are_stable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, area: Area
) -> None:
    record = RECORD.model_copy(
        update={"area": area, "prompt": "Today is {today}. Find the price of a flight on {today+28}."}
    )
    task = task_from_record("shop", record)
    harness = Browsing()
    run_dir = await run_browsing(tmp_path, monkeypatch, harness, task=task)
    [turn] = harness.turns
    [row] = read_results(run_dir / "results.jsonl")
    today = datetime.now(UTC).date()
    assert "{today}" in task.turns[0].text
    assert (
        turn.text
        == f"Today is {today.isoformat()}. Find the price of a flight on {(today + timedelta(days=28)).isoformat()}."
    )
    assert row.task_hash == record_hash(record)
    assert row.details["today"] == today.isoformat()


async def test_browser_trial_records_run_date_without_a_placeholder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = task_from_record("shop", RECORD)
    received: list[JsonObject] = []
    original = browser_evidence.judge_state

    def capture(task, observed, answers, execution):
        received.append(dict(execution))
        return original(task, observed, answers, execution)

    monkeypatch.setattr(browser_evidence, "judge_state", capture)
    harness = Browsing()
    run_dir = await run_browsing(tmp_path, monkeypatch, harness, task=task)
    [row] = read_results(run_dir / "results.jsonl")
    today = datetime.now(UTC).date()
    run_date = f"{today:%A} {today.isoformat()}"
    assert row.details["run_date"] == run_date and "today" not in row.details
    assert len(received) == 1
    assert received[0]["run_date"] == run_date


async def test_missing_task_secret_is_invalid_before_the_harness_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from parallax.harnesses.browser.harnesses import BrowserHarnessCloud

    monkeypatch.delenv("PARALLAX_TEST_SHOP_PASSWORD", raising=False)
    record = RECORD.model_copy(
        update={
            "requires": frozenset({Capability.BROWSER, Capability.CREDENTIALS}),
            "secrets": {"shop_password": "PARALLAX_TEST_SHOP_PASSWORD"},
        }
    )
    task = task_from_record("shop", record)
    harness_plan = HarnessPlan(name="browser-use-cloud", info=BrowserHarnessCloud.info, version="1", config_hash="c")
    (plan,) = runner.plan_trials([task], [harness_plan], ["bu-4.0"], RunOptions(out=tmp_path, isolation=Isolation.HOST))
    session = trials.Session(SimpleNamespace(isolation=Isolation.HOST), tmp_path, None, None, trace_session="s")
    result = await session.trial(plan)
    assert result.result.verdict is Verdict.INVALID
    assert result.result.invalid_reason is not None
    assert (
        "missing secret environment variable PARALLAX_TEST_SHOP_PASSWORD for shop_password"
        in result.result.invalid_reason
    )


async def test_a_trials_own_secret_never_reaches_its_row_or_the_live_feed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A task's secret is the trial's, not the run's: an agent that repeats it must not carry it out of the trial."""
    from tests.core.test_live import PROJECT, FakeClient

    client = FakeClient()
    monkeypatch.setattr(
        runner.LiveFeed, "open", classmethod(lambda cls, run_id, tracked_id: cls(client, PROJECT, run_id, tracked_id))
    )
    monkeypatch.setenv("PARALLAX_TEST_SHOP_PASSWORD", "kettle-pw-5521")
    task = task_from_record(
        "shop", RECORD.model_copy(update={"secrets": {"shop_password": "PARALLAX_TEST_SHOP_PASSWORD"}})
    )
    harness = Browsing(
        [TurnOutput(status=TurnStatus.COMPLETED, answer="logged in with kettle-pw-5521", session_id=None)]
    )
    harness.trial_details = lambda: {"login": "kettle-pw-5521"}  # type: ignore[method-assign]
    run_dir = await run_browsing(tmp_path, monkeypatch, harness, task=task)
    [row] = read_results(run_dir / "results.jsonl")
    assert row.details["login"] == "[REDACTED]"
    [root] = client.roots
    assert root.updates["output"]["answers"] == ["logged in with [REDACTED]"]
    assert "kettle-pw-5521" not in json.dumps([root.updates, [p for _, p in client.sent]], default=str)


async def test_a_judges_prompt_and_reply_are_scrubbed_of_the_trials_secret_in_its_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The judge's prompt carries the agent's answers and trace, so judgments.jsonl is scrubbed like the row."""
    monkeypatch.setenv("PARALLAX_TEST_SHOP_PASSWORD", "kettle-pw-5521")
    task = task_from_record(
        "shop", RECORD.model_copy(update={"secrets": {"shop_password": "PARALLAX_TEST_SHOP_PASSWORD"}})
    )
    call = FallbackCall(
        model="judge", attempt=1, latency_ms=1, prompt="the agent said kettle-pw-5521", reply="kettle-pw-5521"
    )
    judged = Judgment(policy="p", state_sha256="x", questions={}, fallback_calls=(call,))
    grade_checks = trials.grade_checks

    async def with_a_judgment(*args: object, **kwargs: object) -> semantic.Graded:
        return (await grade_checks(*args, **kwargs)).model_copy(update={"judgments": (judged,)})  # type: ignore[arg-type]

    monkeypatch.setattr(trials, "grade_checks", with_a_judgment)
    harness = Browsing([TurnOutput(status=TurnStatus.COMPLETED, answer="done", session_id=None)])
    run_dir = await run_browsing(tmp_path, monkeypatch, harness, task=task)
    journals = list(run_dir.rglob("judgments.jsonl"))
    assert journals
    text = "".join(p.read_text() for p in journals)
    assert "kettle-pw-5521" not in text and "the agent said [REDACTED]" in text


@pytest.mark.parametrize(
    ("costs", "total", "kept"),
    [
        ({"agent": 0.1, "browser": 0.02}, 0.12, {"agent": 0.1, "browser": 0.02}),
        ({"agent": 0.1, "browser": None}, None, {"agent": 0.1}),  # one unknown component: the total is unknown
    ],
)
def test_reported_cost_components_are_the_trials_cost(
    tmp_path: Path, costs: dict[str, float | None], total: float | None, kept: dict[str, float]
) -> None:
    (plan,) = runner.plan_trials(
        [source_task()], [HarnessPlan(name="h", info=INFO, version="1", config_hash="c")], [None],
        RunOptions(out=tmp_path, isolation=Isolation.HOST),
    )  # fmt: skip
    row = result_row(
        plan, verdict=Verdict.FAIL, invalid_reason=None, na_reason=None, status=None, checks=(), usage=(),
        cost_source=CostSource.HARNESS, actual=(), unobserved=False, timings=(None, None, None, None), judge=(),
        same_family=False, web=WebIsolation.NONE, rel_dir=None,
        reported=Transcript(answers=[], costs=costs),
    )  # fmt: skip
    assert row.cost_usd == (pytest.approx(total) if total is not None else None)
    assert row.cost_by_component == kept


# ---------------------------------------------------------------------------
# attempts and environment interruptions
# ---------------------------------------------------------------------------

INTERRUPTED = TurnOutput(
    status=TurnStatus.HARNESS_ERROR, answer="", session_id=None, error="environment interruption: shop returned 503"
)


async def test_every_attempt_keeps_its_row_and_directory_and_an_interruption_waits_before_retrying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits: list[float] = []
    sleep = asyncio.sleep

    async def recorded(delay: float, *args: object) -> None:
        if delay >= 5:  # the retry waits; the embedded servers' own short polls run as they are
            waits.append(delay)
            delay = 0
        await sleep(delay)

    monkeypatch.setattr(asyncio, "sleep", recorded)
    harness = Browsing([INTERRUPTED, INTERRUPTED, TurnOutput(status=TurnStatus.COMPLETED, answer="", session_id=None)])
    run_dir = await run_browsing(tmp_path, monkeypatch, harness, retry_invalid=2, retry_wait_s=5.0)

    rows = read_results(run_dir / "results.jsonl")
    assert [r.attempt for r in rows] == [0, 1, 2]
    assert rows[0].invalid_reason == "environment interruption: shop returned 503"
    assert waits == [5.0, 10.0]  # doubled each round
    dirs = [r.dir for r in rows]
    assert len(set(dirs)) == 3 and all(d is not None and (run_dir / d / "result.json").is_file() for d in dirs)
    assert not (run_dir / str(dirs[0]) / "judgments.jsonl").exists()  # an interrupted attempt is never judged
    loaded = load_run(run_dir)
    assert [r.attempt for r in loaded.results] == [2]


async def test_a_resumed_invalid_trial_takes_the_next_attempt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    await run_browsing(tmp_path, monkeypatch, Browsing([INTERRUPTED]), retry_invalid=0)
    run_dir = await run_browsing(tmp_path, monkeypatch, Browsing([INTERRUPTED]), retry_invalid=0)
    assert [(r.attempt, r.dir) for r in read_results(run_dir / "results.jsonl")] == [
        (0, "trials/browser-find-price/browsing/-/0"),
        (1, "trials/browser-find-price/browsing/-/0-attempt1"),
    ]


async def test_a_trial_the_budget_cannot_hold_is_refused_and_never_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = await run_browsing(
        tmp_path, monkeypatch, Browsing(), repeats=2, concurrency=1, budget_usd=0.5, reserve_usd=0.4, retry_invalid=1
    )
    rows = sorted(read_results(run_dir / "results.jsonl"), key=lambda r: r.repeat)
    assert [r.invalid_reason is not None and "budget refused" in r.invalid_reason for r in rows] == [False, True]
    events = [json.loads(line) for line in (run_dir / "budget.jsonl").read_text().splitlines()]
    assert [e["event"] for e in events] == ["header", "reserve", "settle"]
    assert events[2]["charge_usd"] == pytest.approx(0.30)  # settled from the row's cost


@pytest.mark.parametrize(
    ("kind", "model", "harness_usd", "judge_usd", "spent"),
    [
        (HarnessKind.OPEN, "m", 0.30, 0.02, 0.32),
        (HarnessKind.OPEN, "m", None, 0.02, None),
        (HarnessKind.OPEN, "m", 0.30, None, None),
        (HarnessKind.CONTROL, None, None, 0.02, 0.02),
        (HarnessKind.CONTROL, "m", None, 0.02, None),
    ],
    ids=["both known", "harness unknown", "an unpriced judge call", "a validity control", "a model-driven control"],
)
async def test_the_budget_settles_a_trial_with_its_judges_spend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: HarnessKind,
    model: str | None,
    harness_usd: float | None,
    judge_usd: float | None,
    spent: float | None,
) -> None:
    run_dir = await run_browsing(tmp_path, monkeypatch, Browsing(), retry_invalid=0)
    [row] = read_results(run_dir / "results.jsonl")
    update = {"harness_kind": kind, "model": model, "cost_usd": harness_usd}
    trial = TrialRun(row.model_copy(update=update), None, judge_usd)
    assert trial.spent() == (None if spent is None else pytest.approx(spent))


async def test_a_harness_whose_credentials_cannot_be_forwarded_reserves_nothing_and_is_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = Browsing()
    harness.info = INFO.model_copy(update={"credential_env": ("OPENROUTER_API_KEY",)})
    run_dir = await run_browsing(
        tmp_path, monkeypatch, harness, repeats=2, budget_usd=1.0, reserve_usd=0.4, retry_invalid=2, retry_wait_s=0.0
    )
    rows = read_results(run_dir / "results.jsonl")
    assert len(rows) == 2 and not harness.trials
    assert all(r.invalid_reason and "harness unavailable" in r.invalid_reason for r in rows)
    events = [json.loads(line) for line in (run_dir / "budget.jsonl").read_text().splitlines()]
    assert [e["event"] for e in events] == ["header"]


async def test_a_resume_reopens_the_existing_budget_without_cli_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = await run_browsing(
        tmp_path, monkeypatch, Browsing(), repeats=2, concurrency=1, budget_usd=0.5, reserve_usd=0.4, retry_invalid=0
    )
    journal = run_dir / "budget.jsonl"
    before = journal.read_text()

    await run_browsing(tmp_path, monkeypatch, Browsing(), repeats=2, concurrency=1, retry_invalid=0)

    rows = sorted(read_results(run_dir / "results.jsonl"), key=lambda r: (r.repeat, r.attempt))
    assert rows[-1].repeat == 1
    assert rows[-1].invalid_reason is not None and "budget refused" in rows[-1].invalid_reason
    assert journal.read_text() == before


async def test_runs_sharing_a_budget_journal_share_its_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    budget = {"budget_usd": 0.5, "reserve_usd": 0.4, "budget_journal": tmp_path / "budget.jsonl", "retry_invalid": 0}
    first = await run_browsing(tmp_path, monkeypatch, Browsing(), out=tmp_path / "arm-a", **budget)
    second = await run_browsing(tmp_path, monkeypatch, Browsing(), out=tmp_path / "arm-b", **budget)

    [spent] = read_results(first / "results.jsonl")
    [refused] = read_results(second / "results.jsonl")
    assert "budget refused" not in (spent.invalid_reason or "")
    assert refused.invalid_reason is not None and "budget refused" in refused.invalid_reason
    assert not (first / "budget.jsonl").exists() and not (second / "budget.jsonl").exists()


async def test_a_named_budget_journal_that_does_not_exist_is_refused_without_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="no campaign budget journal"):
        await run_browsing(tmp_path, monkeypatch, Browsing(), budget_journal=tmp_path / "typo.jsonl")
    assert not (tmp_path / "run").exists()


# ---------------------------------------------------------------------------
# the browser judge
# ---------------------------------------------------------------------------


JUDGES = JudgePanel(models=("m/judge",))
JUDGE_ROUTE = JudgeConfig(base_url="https://fake/v1", api_key="t")


def panel_answering(answers: dict[str, bool | None], seen: list[JsonObject], why: str = "seen") -> httpx.MockTransport:
    """A judge panel that answers each question it is asked with `answers` (null when none is given, so a test names
    only the questions it cares about), recording the evidence it was sent."""

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        content = body["messages"][1]["content"]
        seen.append(json.loads(content if isinstance(content, str) else content[0]["text"]))
        items = [{"q": q, "why": why, "yes": answers.get(q)} for q in seen[-1]["questions"]]
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"items": items})}}]})

    return httpx.MockTransport(handle)


async def grade(product: JsonObject | None, transport: httpx.MockTransport) -> semantic.Graded:
    async with httpx.AsyncClient(transport=transport) as client:
        return await semantic.grade_checks(
            source_task(), None, JUDGES, JUDGE_ROUTE, None, client=client,
            execution={"status": "completed"}, product=product, answers=("$24.00",),
        )  # fmt: skip


@pytest.mark.parametrize(
    ("available", "satisfied", "verdict"),
    [
        (True, True, Verdict.PASS),
        (True, False, Verdict.FAIL),
        (False, True, Verdict.INVALID),  # evidence the judge finds unavailable measured no agent
        (None, True, Verdict.INVALID),  # the panel abstained: unjudged
    ],
)
async def test_the_browser_policy_answers_both_questions(
    available: bool | None, satisfied: bool | None, verdict: Verdict
) -> None:
    seen: list[JsonObject] = []
    answers = {"evidence_available": available, "task_satisfied": satisfied}
    graded = await grade({"browser": OBSERVED.model_dump(mode="json")}, panel_answering(answers, seen))
    assert decide(None, [], TrajectoryStatus.COMPLETED, graded.checks)[0] is verdict
    (body,) = seen
    state = body["evidence"]
    assert state["data"] == RECORD.data and state["answer"] == "$24.00"
    assert [p["id"] for p in state["pages"]] == ["page-1", "page-2"] and state["timeline"][0]["saw"] == "page-1"
    assert graded.judge_identity == identity(browser_evidence.JUDGE, JUDGES, JUDGE_ROUTE)


@pytest.mark.parametrize(
    ("site", "interruption", "retried"),
    [
        (True, True, True),  # the judge puts the unavailable evidence down to the site: waited out and re-run
        (False, False, False),  # the agent's own doing, or missing observations: left as a judgment
        (None, False, False),  # the panel abstained on the cause: left as it stands
    ],
)
async def test_a_judge_found_site_failure_is_an_environment_interruption_that_is_retried(
    site: bool | None, interruption: bool, retried: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answers = {"evidence_available": False, "task_satisfied": None, "site_interruption": site}
    graded = await grade({"browser": OBSERVED.model_dump(mode="json")}, panel_answering(answers, []))
    verdict, reason = decide(None, [], TrajectoryStatus.COMPLETED, graded.checks)
    assert verdict is Verdict.INVALID and reason is not None
    assert reason.startswith(ENVIRONMENT_INTERRUPTION) is interruption
    # The same row policy that retries a harness-reported outage reads the reason, whatever harness produced it.
    (row,) = read_results(await run_browsing(tmp_path, monkeypatch, Browsing(), retry_invalid=0) / "results.jsonl")
    assert runner.transient_invalid(row.model_copy(update={"invalid_reason": reason})) is retried


async def test_a_judge_reason_holding_a_semicolon_does_not_hide_a_site_failure_from_the_retry_policy() -> None:
    answers = {"evidence_available": False, "task_satisfied": None, "site_interruption": True}
    transport = panel_answering(answers, [], why="the site returned 503; a transient outage")
    graded = await grade({"browser": OBSERVED.model_dump(mode="json")}, transport)
    _, reason = decide(None, [], TrajectoryStatus.COMPLETED, graded.checks)
    assert reason is not None and reason.startswith(ENVIRONMENT_INTERRUPTION)
    row = TrialResult.model_construct(verdict=Verdict.INVALID, invalid_reason=reason, status=TrajectoryStatus.COMPLETED)
    assert runner.transient_invalid(row) is True


async def test_a_site_failure_the_agent_did_not_cause_is_not_asked_about_when_the_evidence_is_available() -> None:
    answers = {"evidence_available": True, "task_satisfied": False, "site_interruption": True}
    graded = await grade({"browser": OBSERVED.model_dump(mode="json")}, panel_answering(answers, []))
    assert decide(None, [], TrajectoryStatus.COMPLETED, graded.checks)[0] is Verdict.FAIL


async def test_a_page_read_again_as_the_final_page_is_listed_once() -> None:
    seen: list[JsonObject] = []
    revisit = OBSERVED.model_copy(update={"final_page": OBSERVED.pages[0]})
    await grade(
        {"browser": revisit.model_dump(mode="json")},
        panel_answering({"evidence_available": True, "task_satisfied": True}, seen),
    )
    (body,) = seen
    assert [(p["id"], p.get("final")) for p in body["evidence"]["pages"]] == [("page-1", True)]


@pytest.mark.parametrize(
    ("product", "detail"),
    [
        (None, "reported no browser evidence"),
        ({"browser": {"final_page": None, "answer": "$24.00"}}, "no record of a page or a step"),
        ({"browser": {"final_page": None}}, "malformed"),
        (
            {"browser": {**OBSERVED.model_dump(mode="json"), "steps": [{"url": "u", "action": "a", "page": 7}]}},
            "page 7",
        ),
    ],
)
async def test_missing_browser_evidence_is_unjudged_without_a_request(product: JsonObject | None, detail: str) -> None:
    def unexpected(request: httpx.Request) -> httpx.Response:
        pytest.fail("evidence that cannot be judged must not be sent")

    graded = await grade(product, httpx.MockTransport(unexpected))
    assert all(c.passed is None and detail in c.detail for c in graded.checks)


async def test_a_screenshot_reaches_the_fallback_as_an_image() -> None:
    seen: list[JsonObject] = []

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        items = [
            {"q": q, "why": "seen", "yes": True} for q in ("evidence_available", "task_satisfied", "site_interruption")
        ]
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"items": items})}}]})

    shot = OBSERVED.model_copy(
        update={"final_page": OBSERVED.final_page.model_copy(update={"screenshot_png_b64": png()})}
    )  # type: ignore[union-attr]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        graded = await semantic.grade_checks(
            source_task(), None, JudgePanel(models=("anthropic/claude-opus-5.5",)), JUDGE_ROUTE, None, client=client,
            execution={"status": "completed"}, product={"browser": shot.model_dump(mode="json")}, answers=("$24.00",),
        )  # fmt: skip
    (body,) = seen
    content = body["messages"][1]["content"]
    assert [p["image_url"]["url"] for p in content if p["type"] == "image_url"] == ["data:image/png;base64," + png()]
    assert png() not in content[0]["text"]  # the image travels once, as an image, never also as text
    assert all(c.passed is True for c in graded.checks)


PAGE_TEXT = 'Blue kettle, 1.7 litres, émaillé "steel".\n' * 120
CONTROLS = [{"field": f"option-{i}", "value": "x" * 40} for i in range(60)]


@pytest.mark.parametrize(
    "pages",
    [
        [{"id": "page-1", "url": "u1", "title": "t", "text": PAGE_TEXT}],
        [{"id": "page-1", "url": "u1", "title": "t", "text": PAGE_TEXT, "controls": CONTROLS}],
        [
            {"id": "page-1", "url": "u1", "title": "t", "text": "short"},
            {
                "id": "page-2",
                "url": "u2",
                "title": "t",
                "text": PAGE_TEXT,
                "screenshot": "data:image/png;base64," + png(),
            },
            {"id": "page-3", "url": "u3", "title": "t", "text": "", "controls": CONTROLS},
        ],
    ],
)
def test_a_split_state_sends_every_byte_of_every_page_once_within_the_limit(pages: list[JsonObject]) -> None:
    limit = 1500
    state: JsonObject = {"task": {"id": "t"}, "answer": "$24.00", "pages": pages}
    divided = parts(state, limit)
    assert len(divided) > 1
    assert all(browser_evidence._size(part) <= limit for part in divided)  # noqa: SLF001
    assert all(
        {k: v for k, v in part.items() if k != "pages"} == {"task": {"id": "t"}, "answer": "$24.00"} for part in divided
    )
    pieces = [piece for part in divided for piece in part["pages"]]  # type: ignore[union-attr]
    for page in pages:
        mine = [p for p in pieces if p["id"] == page["id"]]  # type: ignore[index]
        assert "".join(str(p.get("text", "")) for p in mine) == page["text"]  # type: ignore[union-attr]
        assert [c for p in mine for c in p.get("controls", [])] == page.get("controls", [])  # type: ignore[union-attr]
        assert [p["screenshot"] for p in mine if "screenshot" in p] == (
            [page["screenshot"]] if "screenshot" in page else []
        )  # type: ignore[index,operator]


@pytest.mark.parametrize(
    ("answers", "want"),
    [((False, True), False), ((True, None), True), ((None, True, False), False), ((None, None), None)],
)
def test_part_decisions_combine_with_a_false_standing(answers: tuple[bool | None, ...], want: bool | None) -> None:
    assert combined([Decision(passed=a, source="llm", reason=str(a)) for a in answers]).passed is want


# ---------------------------------------------------------------------------
# judging identity
# ---------------------------------------------------------------------------

POLICY = JudgePolicy(name="p-v1", questions={"q": "Is it done?"}, evidence_form="f-v1", part_bytes=1000)
PANEL, CONFIG = JudgePanel(models=("m/a",)), JudgeConfig(base_url="https://judge/v1", api_key="k")


@pytest.mark.parametrize(
    ("change", "same"),
    [
        (lambda: (POLICY, PANEL, CONFIG.model_copy(update={"api_key": "other"})), True),  # a key is no identity
        (lambda: (POLICY.model_copy(update={"questions": {"q": "Is it finished?"}}), PANEL, CONFIG), False),
        (lambda: (POLICY.model_copy(update={"evidence_form": "f-v2"}), PANEL, CONFIG), False),
        (lambda: (POLICY.model_copy(update={"part_bytes": 2000}), PANEL, CONFIG), False),
        (lambda: (POLICY, JudgePanel(models=("m/b",)), CONFIG), False),
        (lambda: (POLICY, PANEL, CONFIG.model_copy(update={"base_url": "https://other/v1"})), False),
        (lambda: (POLICY, None, None), False),
    ],
)
def test_a_judging_identity_moves_with_everything_its_judge_uses(
    change: Callable[[], tuple[JudgePolicy, JudgePanel | None, JudgeConfig | None]], same: bool
) -> None:
    assert (identity(*change()) == identity(POLICY, PANEL, CONFIG)) is same


def test_a_run_of_source_tasks_adds_its_policys_identity_and_a_world_run_keeps_its_own() -> None:
    world = semantic.policy_identity()
    assert semantic.policy_identity(discover([TASKS])) == world
    sourced = semantic.policy_identity([source_task()])
    assert sourced.startswith(world + ":browser-evidence-v2:")
    assert extensions.grading_policies()["browser-evidence-v2"].judge is browser_evidence.JUDGE


def row(identity_: str | None, verdict: Verdict = Verdict.PASS) -> TrialResult:
    rows = read_results(Path(__file__).parent / "fixtures" / "runs" / "r1" / "results.jsonl")
    return rows[0].model_copy(update={"judge_identity": identity_, "verdict": verdict})


@pytest.mark.parametrize(
    ("identities", "want"),
    [(("a", "a"), "a"), ((None, None), None), (("a", "b"), MixedJudgeIdentities), (("a", None), MixedJudgeIdentities)],
)
def test_rows_graded_under_different_identities_never_pool(
    identities: tuple[str | None, ...], want: str | type[Exception] | None
) -> None:
    rows = [row(i) for i in identities]
    if isinstance(want, type):
        with pytest.raises(want, match="cannot pool"):
            judge_identity(rows)
        with pytest.raises(want):
            row_scores(rows, k=1, seed=0)
    else:
        assert judge_identity(rows) == want
        row_scores(rows, k=1, seed=0)


def test_a_row_refused_before_judging_does_not_split_the_identity() -> None:
    assert judge_identity([row("a"), row(None, Verdict.INVALID)]) == "a"


def test_a_source_filter_selects_a_source_task_by_its_id(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import dataclass

    from parallax import plugins
    from parallax.task import SOURCES, resolve

    @dataclass(frozen=True)
    class Source:
        name: str
        value: str = "fake.module:records"

        def load(self) -> Callable[[], list[TaskRecord]]:
            return lambda: [RECORD, RECORD.model_copy(update={"id": "browser-other"})]

    monkeypatch.setattr(plugins, "entry_points_in", lambda group: [Source("shop")] if group == SOURCES else [])
    assert [t.id for t in resolve(["source=shop", "browser-find-price"], suites={})] == ["browser-find-price"]


async def test_a_task_that_authorizes_its_actions_runs_on_a_harness_that_never_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert Capability.AUTHORIZATION not in Browsing.info.capabilities
    harness = Browsing()
    task = task_from_record("shop", RECORD.model_copy(update={"authorizes": True}))
    run_dir = await run_browsing(tmp_path, monkeypatch, harness, task=task)
    (row,) = read_results(run_dir / "results.jsonl")
    assert harness.trials and row.na_reason is None


def test_reading_authorization_from_authorizes_is_part_of_the_judge_identity() -> None:
    # Before `authorizes`, a task authorized its actions by requiring `authorization`; a verdict judged under that
    # rule must not be reused as one judged under this one.
    assert "`authorizes`" in browser_evidence.JUDGE.evidence_form


# ---------------------------------------------------------------------------
# regrading a finished run
# ---------------------------------------------------------------------------


async def test_a_run_regraded_under_a_judge_takes_its_verdicts_and_leaves_the_source_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from parallax.regrade import regrade

    source = await run_browsing(tmp_path, monkeypatch, Browsing())
    (before,) = read_results(source / "results.jsonl")
    assert before.verdict is Verdict.INVALID  # offline, no judge decided it
    monkeypatch.setenv("PARALLAX_JUDGE_API_KEY", "t")
    monkeypatch.setenv("PARALLAX_JUDGE_BASE_URL", "https://fake/v1")
    seen: list[JsonObject] = []
    transport = panel_answering({"evidence_available": True, "task_satisfied": True}, seen)
    async with httpx.AsyncClient(transport=transport) as client:
        done = await regrade(source, tmp_path / "regraded", [source_task()], ["m/judge"], client=client)

    (row,) = read_results(done.out / "results.jsonl")
    assert (done.regraded, done.kept) == (1, 0)
    assert row.verdict is Verdict.PASS and row.judge == ("m/judge",)
    assert row.key == before.key and row.details == before.details and row.cost_usd == before.cost_usd
    assert seen[0]["evidence"]["answer"] == "$24.00"
    assert len((done.out / row.dir / "judgments.jsonl").read_text().splitlines()) == 1  # type: ignore[operator]
    assert json.loads((done.out / "manifest.json").read_text())["judge"] == ["m/judge"]
    assert (done.out / "upload.json").is_file()  # sealed, so `parallax upload --resume` finds it
    assert read_results(source / "results.jsonl") == [before]


async def test_a_task_that_changed_since_the_run_is_not_regraded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from parallax.regrade import RegradeError, regrade

    source = await run_browsing(tmp_path, monkeypatch, Browsing())
    changed = task_from_record("shop", RECORD.model_copy(update={"prompt": "Find the price of the red kettle."}))
    monkeypatch.setenv("PARALLAX_JUDGE_API_KEY", "t")
    with pytest.raises(RegradeError, match="changed since the run"):
        await regrade(source, tmp_path / "regraded", [changed], ["m/judge"])
    assert not (tmp_path / "regraded").exists()


async def test_a_regraded_runs_identity_names_the_requested_panel_not_the_environments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from parallax.regrade import regrade

    source = await run_browsing(tmp_path, monkeypatch, Browsing())
    monkeypatch.setenv("PARALLAX_JUDGE_API_KEY", "t")
    monkeypatch.setenv("PARALLAX_JUDGE_MODELS", "m/other")
    transport = panel_answering({"evidence_available": True, "task_satisfied": True}, [])
    async with httpx.AsyncClient(transport=transport) as client:
        done = await regrade(source, tmp_path / "regraded", [source_task()], ["m/judge"], client=client)
    (row,) = read_results(done.out / "results.jsonl")
    manifest = json.loads((done.out / "manifest.json").read_text())
    assert manifest["grading_policy"].endswith(row.judge_identity)


@pytest.mark.parametrize(
    ("out", "concurrency", "match"), [("run/regraded", 8, "inside the source"), ("x", 0, "at least 1")]
)
async def test_a_regrade_into_its_source_or_without_concurrency_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, out: str, concurrency: int, match: str
) -> None:
    from parallax.regrade import RegradeError, regrade

    source = await run_browsing(tmp_path, monkeypatch, Browsing())
    monkeypatch.setenv("PARALLAX_JUDGE_API_KEY", "t")
    with pytest.raises(RegradeError, match=match):
        await regrade(source, tmp_path / out, [source_task()], ["m/judge"], concurrency)
    assert not (tmp_path / out).exists()


async def test_a_row_no_judge_decided_is_kept_without_the_source_panel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from parallax.regrade import regrade

    monkeypatch.setenv("PARALLAX_JUDGE_API_KEY", "t")
    monkeypatch.setenv("PARALLAX_JUDGE_BASE_URL", "http://127.0.0.1:9/v1")  # refuses at once: nothing leaves the host
    source = await run_browsing(tmp_path, monkeypatch, Browsing(), judge=("m/old",))
    (before,) = read_results(source / "results.jsonl")
    assert before.judge == ("m/old",)
    (source / before.dir / "judgments.jsonl").unlink()  # type: ignore[operator]  # as a boot error leaves it
    done = await regrade(source, tmp_path / "regraded", [source_task()], ["m/judge"])
    (row,) = read_results(done.out / "results.jsonl")
    assert (done.regraded, done.kept) == (0, 1)
    assert row.judge == () and row.verdict is before.verdict


async def test_a_regrade_that_fails_leaves_no_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from parallax import regrade as regrading

    source = await run_browsing(tmp_path, monkeypatch, Browsing())
    monkeypatch.setenv("PARALLAX_JUDGE_API_KEY", "t")

    async def boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("judge down")

    monkeypatch.setattr(regrading, "regrade_trial", boom)
    with pytest.raises(RuntimeError, match="judge down"):
        await regrading.regrade(source, tmp_path / "regraded", [source_task()], ["m/judge"])
    assert sorted(p.name for p in tmp_path.iterdir() if "regraded" in p.name) == []
