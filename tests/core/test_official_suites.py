import asyncio
import base64
import contextlib
import hashlib
import importlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
from cryptography.fernet import Fernet
from parallax import judging, official_bridge, trials
from parallax import official_suites as official
from parallax.extensions import GradeRequest
from parallax.grading import decide
from parallax.judge import JudgeConfig, JudgePanel
from parallax.models import CheckResult, FailureMode, Isolation, TrajectoryStatus, Verdict
from parallax.official_bridge import failure
from parallax.results import read_results
from parallax.runner import RunOptions, run_async
from parallax.semantic import Graded
from parallax.task import discover, task_from_record

FIXTURES = Path(__file__).parent / "fixtures"


def _spec(source: str = "fixture-suite") -> official.SuiteSpec:
    data = b"fixture"
    return official.SuiteSpec(
        source=source,
        policy="fixture-policy-v1",
        upstream_commit="fixture-revision",
        dataset_url="https://example.invalid/dataset",
        dataset_sha256=hashlib.sha256(data).hexdigest(),
        dataset_revision="fixture-revision",
        expected_count=1,
    )


def test_fetch_dataset_verifies_and_atomically_caches_bytes(tmp_path):
    spec = _spec()
    calls = 0

    def send(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, content=b"fixture", request=request)

    transport = httpx.MockTransport(send)
    assert official.fetch_dataset(spec, cache=tmp_path, transport=transport) == b"fixture"
    assert official.fetch_dataset(spec, cache=tmp_path, transport=httpx.MockTransport(lambda _: 500)) == b"fixture"
    assert calls == 1


def test_fetch_dataset_rejects_bad_download_without_leaving_cache(tmp_path):
    spec = _spec()
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=b"wrong", request=request))
    with pytest.raises(official.OfficialSuiteError, match="sha256 mismatch"):
        official.fetch_dataset(spec, cache=tmp_path, transport=transport)
    assert not list(tmp_path.iterdir())


def test_bu_dataset_decrypts_in_memory():
    key = base64.urlsafe_b64encode(hashlib.sha256(b"BU_Bench_V2").digest())
    encrypted = base64.b64encode(
        Fernet(key).encrypt(json.dumps({"tasks": [{"task_id": "a", "task": "do it"}]}).encode())
    )
    assert official._bu_rows(encrypted)[0]["task_id"] == "a"


def test_online_record_keeps_the_published_row_and_validates_start_site():
    row = {
        "task_id": "row-1",
        "confirmed_task": "Complete the task",
        "website": "https://example.test/start",
        "metadata": {"keep": True},
    }
    record = official._record(official.MIND2WEB_SPEC, row, 0, set())
    assert record.data["record"] == row
    assert record.data["website"] == row["website"]
    assert record.prompt == "Start at https://example.test/start. Complete the task"
    with pytest.raises(official.OfficialSuiteError, match="usable website"):
        official._record(
            official.MIND2WEB_SPEC,
            {**row, "website": "file:///tmp/no"},
            0,
            set(),
        )


@pytest.mark.asyncio
async def test_grade_sends_any_browser_evidence_to_the_upstream_judge(monkeypatch):
    row = {"task_id": "row-1", "confirmed_task": "Complete the task", "website": "https://example.test/start"}
    record = official._record(official.MIND2WEB_SPEC, row, 0, set())
    task = task_from_record(official.ONLINE_MIND2WEB, record)
    product = {
        "browser": {
            "final_page": {
                "url": "https://example.test/done",
                "title": "Done",
                "text": "Finished",
                "screenshot_png_b64": "iVBORw==",
            },
            "answer": "Finished",
            "steps": [{"url": "https://example.test/start", "action": "click"}],
            "pages": [],
        }
    }
    request = GradeRequest(
        task=task,
        evidence=None,
        answers=("Finished",),
        product=product,
        execution={},
        harness_model="agent/model",
        panel=JudgePanel(models=("configured/model",)),
        judge_config=JudgeConfig(base_url="https://judge.invalid/v1", api_key="test"),
        client=httpx.AsyncClient(),
    )
    seen: dict[str, object] = {}

    async def bridge(_spec, _request, payload):
        seen.update(payload)
        return {
            "passed": True,
            "score": 1.0,
            "reason": "Thoughts: the final page shows the task done. Status: success",
            "calls": [RECORDED_CALL, {**RECORDED_CALL, "cost_usd": 0.5}],
        }

    monkeypatch.setattr(official, "_bridge", bridge)
    monkeypatch.setattr(
        official,
        "_config",
        lambda _request, _spec: official._Config(
            root=task.path,
            python=task.path / "python",
            base_url="https://judge.invalid/v1",
            api_key="test",
            routing={"provider": {"require_parameters": True}},
        ),
    )
    graded = await official._grade(official.MIND2WEB_SPEC, request)
    await request.client.aclose()
    assert graded.checks[0].passed is True
    assert graded.unpriced_calls == 0
    assert [j.cost() for j in graded.judgments] == [(0.500034, 0)]  # every metered call, so the budget settles it
    # The judge's own reasoning is kept, so an audit can read why the trial passed.
    assert graded.judgments[0].decisions["upstream"].reason.endswith("Status: success")
    assert graded.judge_identity and official.MIND2WEB_UPSTREAM_COMMIT in graded.judge_identity
    assert "configured/model" in graded.judge_identity
    # The bridge sends the judge the reply budget and sampling Parallax's own judge pins for that model.
    assert seen["max_tokens"] == judging.FALLBACK_MAX_TOKENS
    assert seen["sampling"] == judging.FALLBACK_SAMPLING.get("configured/model", {})
    assert seen["routing"] == {"provider": {"require_parameters": True}}
    assert graded.judge_identity and 'routing-{"provider":{"require_parameters":true}}' in graded.judge_identity
    assert seen["task"] == "Complete the task"
    assert seen["screenshots"] == ["iVBORw=="]
    assert seen["actions"]


# One OpenRouter chat completion, recorded 2026-11-17 from `openai/gpt-6.1-terra`.
RECORDED_COMPLETION = {
    "id": "gen-1794933477-hSiIOlRqkxpmRybbCoHT",
    "object": "chat.completion",
    "created": 1794933477,
    "model": "openai/gpt-6.1-terra",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
    "usage": {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14, "cost": 3.4e-05, "is_byok": False},
}
RECORDED_CALL = {
    "generation_id": RECORDED_COMPLETION["id"],
    "input_tokens": 9,
    "output_tokens": 5,
    "cost_usd": 3.4e-05,
    "latency_ms": 0,
}


@pytest.fixture
def restore_judge_sdk(monkeypatch):
    completions = importlib.import_module("openai.resources.chat.completions")
    base = importlib.import_module("openai._base_client")
    for cls, name in ((completions.Completions, "create"), (completions.AsyncCompletions, "create"),
                      (base.BaseClient, "_build_request")):  # fmt: skip
        monkeypatch.setattr(cls, name, getattr(cls, name))


@pytest.fixture
def judge_calls(restore_judge_sdk) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []
    official_bridge._meter(calls, [])
    return calls


@pytest.mark.parametrize("asynchronous", [False, True])
def test_the_bridge_records_each_judge_call_with_the_price_the_endpoint_reported(judge_calls, asynchronous):
    """2026-11-17: the bridge reported no price, so every Online-Mind2Web trial kept its full budget hold and half the
    smoke was refused; the judge's spend was only visible on the key."""
    calls = judge_calls
    reply = httpx.MockTransport(lambda _request: httpx.Response(200, json=RECORDED_COMPLETION))
    message = [{"role": "user", "content": "Reply with OK"}]
    if asynchronous:
        client = openai.AsyncOpenAI(
            api_key="test", base_url="https://judge.invalid/v1", http_client=httpx.AsyncClient(transport=reply)
        )
        asyncio.run(client.chat.completions.create(model="openai/gpt-6.1-terra", messages=message))
    else:
        client = openai.OpenAI(
            api_key="test", base_url="https://judge.invalid/v1", http_client=httpx.Client(transport=reply)
        )
        client.chat.completions.create(model="openai/gpt-6.1-terra", messages=message)
    assert [{**call, "latency_ms": 0} for call in calls] == [RECORDED_CALL]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_retried_judge_call_leaves_the_judge_cost_unknown(judge_calls, asynchronous):
    """The SDK retries inside `create`, and the first attempt may already have been billed, so the price the final
    response reports is not the whole spend."""
    calls = judge_calls
    replies = iter((httpx.Response(500, json={}), httpx.Response(200, json=RECORDED_COMPLETION)))
    reply = httpx.MockTransport(lambda _request: next(replies))
    message = [{"role": "user", "content": "Reply with OK"}]
    if asynchronous:
        http = httpx.AsyncClient(transport=reply)
        client = openai.AsyncOpenAI(
            api_key="test", base_url="https://judge.invalid/v1", http_client=http, max_retries=1
        )
        asyncio.run(client.chat.completions.create(model="openai/gpt-6.1-terra", messages=message))
    else:
        http = httpx.Client(transport=reply)
        client = openai.OpenAI(api_key="test", base_url="https://judge.invalid/v1", http_client=http, max_retries=1)
        client.chat.completions.create(model="openai/gpt-6.1-terra", messages=message)
    assert [call["cost_usd"] for call in calls] == [None, RECORDED_CALL["cost_usd"]]
    judgment = official._judgment(official.MIND2WEB_SPEC, "openai/gpt-6.1-terra", {}, {"calls": calls})
    assert judgment is not None and judgment.cost()[1] == 1  # one unpriced attempt: the budget keeps the hold


def test_a_retry_that_fails_before_it_is_sent_is_not_metered_as_an_attempt(monkeypatch):
    """Only an attempt the SDK has built can be sent and billed: a retry whose request cannot be built records just
    the error `create` raises."""
    base = importlib.import_module("openai._base_client")
    build_request = base.BaseClient._build_request

    def build(self, options, *, retries_taken=0):
        if retries_taken:
            raise RuntimeError("request could not be built")
        return build_request(self, options, retries_taken=retries_taken)

    monkeypatch.setattr(base.BaseClient, "_build_request", build)
    completions = importlib.import_module("openai.resources.chat.completions")
    monkeypatch.setattr(completions.Completions, "create", completions.Completions.create)
    calls: list[dict[str, object]] = []
    official_bridge._meter(calls, [])
    http = httpx.Client(transport=httpx.MockTransport(lambda _request: httpx.Response(500, json={})))
    client = openai.OpenAI(api_key="test", base_url="https://judge.invalid/v1", http_client=http, max_retries=1)
    with pytest.raises(RuntimeError):
        client.chat.completions.create(model="openai/gpt-6.1-terra", messages=[{"role": "user", "content": "OK"}])
    assert [call["error"] for call in calls] == ["RuntimeError"]


@pytest.mark.parametrize(
    ("host", "status", "message", "terminal"),
    [
        ("openrouter.ai", 403, "Key limit exceeded (daily limit)", True),
        ("openrouter.ai", 403, "Forbidden", False),
        ("openrouter.ai", 429, "Key limit exceeded (daily limit)", False),
        ("judge.invalid", 403, "Key limit exceeded (daily limit)", False),
    ],
)
@pytest.mark.parametrize("swallowed", [False, True])
@pytest.mark.asyncio
async def test_official_bridge_preserves_judge_rejection(
    monkeypatch, restore_judge_sdk, tmp_path, host, status, message, terminal, swallowed
):
    base_url = f"https://{host}/api/v1"
    row = {"task_id": "row-1", "confirmed_task": "Complete the task", "website": "https://example.test/start"}
    task = task_from_record(official.ONLINE_MIND2WEB, official._record(official.MIND2WEB_SPEC, row, 0, set()))
    page = {"url": "https://example.test/done", "title": "Done", "text": "Finished", "screenshot_png_b64": "iVBORw=="}
    config = JudgeConfig(base_url=base_url, api_key="test")
    transport = httpx.MockTransport(
        lambda _request: httpx.Response(status, json={"error": {"code": status, "message": message}})
    )
    with httpx.Client(transport=transport) as http:
        client = openai.OpenAI(api_key="test", base_url=base_url, http_client=http, max_retries=0)

        def judge(_payload):
            try:
                client.chat.completions.create(model="configured/model", messages=[{"role": "user", "content": "OK"}])
            except openai.APIStatusError:
                if not swallowed:
                    raise
                return {"passed": False, "score": 0.0}
            pytest.fail("test response must be rejected")

        class Process:
            returncode = 0

            async def communicate(self, stdin):
                output, errors = io.StringIO(), io.StringIO()
                monkeypatch.setattr(sys, "stdin", io.StringIO(stdin.decode()))
                with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                    try:
                        official_bridge.main()
                    except openai.APIStatusError as exc:
                        errors.write(failure(exc, "test"))
                        self.returncode = 1
                return output.getvalue().encode(), errors.getvalue().encode()

        async def start_bridge(*_args, **_kwargs):
            return Process()

        monkeypatch.setattr(official_bridge, "_root", lambda _payload: None)
        monkeypatch.setattr(official_bridge, "_judge_mind2web", judge)
        monkeypatch.setattr(asyncio, "create_subprocess_exec", start_bridge)
        monkeypatch.setenv("PARALLAX_OFFICIAL_ONLINE_MIND2WEB_ROOT", str(tmp_path))
        monkeypatch.setenv("PARALLAX_OFFICIAL_ONLINE_MIND2WEB_JUDGE_PYTHON", sys.executable)

        async with httpx.AsyncClient() as async_client:
            graded = await official._grade(
                official.MIND2WEB_SPEC,
                GradeRequest(
                    task=task,
                    evidence=None,
                    answers=("Finished",),
                    product={"browser": {"final_page": page, "answer": "Finished", "steps": [], "pages": []}},
                    execution={},
                    harness_model=None,
                    panel=JudgePanel(models=("configured/model",)),
                    judge_config=config,
                    client=async_client,
                ),
            )

    assert config.daily_cap_reason == (f"HTTP {status}: {message}" if terminal else None)
    assert graded.checks[0].passed is (None if terminal or not swallowed else False)
    assert graded.unpriced_calls + sum(record.cost()[1] for record in graded.judgments) == 1
    if terminal:
        assert not graded.judgments[0].decisions


@pytest.mark.asyncio
async def test_a_bridge_that_fails_leaves_the_judge_cost_unknown(monkeypatch):
    row = {"task_id": "row-1", "confirmed_task": "Complete the task", "website": "https://example.test/start"}
    task = task_from_record(official.ONLINE_MIND2WEB, official._record(official.MIND2WEB_SPEC, row, 0, set()))
    page = {"url": "https://example.test/done", "title": "Done", "text": "Finished", "screenshot_png_b64": "iVBORw=="}
    request = GradeRequest(
        task=task,
        evidence=None,
        answers=("Finished",),
        product={"browser": {"final_page": page, "answer": "Finished", "steps": [], "pages": []}},
        execution={},
        harness_model=None,
        panel=JudgePanel(models=("configured/model",)),
        judge_config=JudgeConfig(base_url="https://judge.invalid/v1", api_key="test"),
        client=httpx.AsyncClient(),
    )

    async def bridge(_spec, _request, _payload):
        raise official.OfficialSuiteError("judge bridge exited 1")

    monkeypatch.setattr(official, "_bridge", bridge)
    monkeypatch.setattr(
        official,
        "_config",
        lambda _request, _spec: official._Config(
            root=task.path, python=task.path / "python", base_url="https://judge.invalid/v1", api_key="test", routing={}
        ),
    )
    graded = await official._grade(official.MIND2WEB_SPEC, request)
    await request.client.aclose()
    assert graded.checks[0].passed is None
    assert graded.unpriced_calls == 1  # it may have reached the judge before failing, so the budget keeps the hold


@pytest.mark.asyncio
async def test_a_judge_that_cannot_start_leaves_the_judge_cost_known(monkeypatch):
    monkeypatch.delenv("PARALLAX_OFFICIAL_ONLINE_JUDGE_MODEL", raising=False)
    row = {"task_id": "row-1", "confirmed_task": "Complete the task", "website": "https://example.test/start"}
    task = task_from_record(official.ONLINE_MIND2WEB, official._record(official.MIND2WEB_SPEC, row, 0, set()))
    page = {"url": "https://example.test/done", "title": "Done", "text": "Finished", "screenshot_png_b64": "iVBORw=="}
    request = GradeRequest(
        task=task,
        evidence=None,
        answers=("Finished",),
        product={"browser": {"final_page": page, "answer": "Finished", "steps": [], "pages": []}},
        execution={},
        harness_model=None,
        panel=None,
        judge_config=None,
        client=httpx.AsyncClient(),
    )
    graded = await official._grade(official.MIND2WEB_SPEC, request)
    await request.client.aclose()
    assert graded.checks[0].passed is None and "official judge unavailable" in graded.checks[0].detail
    assert graded.unpriced_calls == 0  # nothing reached the upstream judge, so the budget can release the hold


@pytest.mark.asyncio
async def test_environment_interruption_remains_retryable(monkeypatch):
    row = {"task_id": "row-1", "confirmed_task": "Complete the task", "website": "https://example.test/start"}
    task = task_from_record(official.ONLINE_MIND2WEB, official._record(official.MIND2WEB_SPEC, row, 0, set()))
    request = GradeRequest(
        task=task,
        evidence=None,
        answers=(),
        product={"browser": {"final_page": None, "answer": None, "steps": [], "pages": []}},
        execution={"error": "environment interruption: site unavailable"},
        harness_model=None,
        panel=None,
        judge_config=None,
        client=httpx.AsyncClient(),
    )
    graded = await official._grade(official.MIND2WEB_SPEC, request)
    await request.client.aclose()
    assert graded.checks[0].passed is None
    _, reason = decide(None, (), TrajectoryStatus.COMPLETED, graded.checks)
    assert reason == "environment interruption: site unavailable"


@pytest.mark.asyncio
async def test_a_published_judge_score_is_the_trial_score(tmp_path, monkeypatch):
    async def partial(*_: object, **__: object) -> Graded:
        check = CheckResult(
            id="upstream_judge", kind="rubric", mode=FailureMode.WRONG_OUTPUT, gate=True, advisory=False,
            weight=1.0, passed=False, detail="",
        )  # fmt: skip
        return Graded(checks=(check,), score=0.6)

    monkeypatch.setattr(trials, "grade_checks", partial)
    out = await run_async(
        discover([FIXTURES / "tasks"]),
        ["null-claim"],
        [None],
        RunOptions(out=tmp_path / "run", isolation=Isolation.HOST, quiet=True),
    )
    rows = read_results(out / "results.jsonl")
    assert rows and all(r.verdict is Verdict.FAIL and r.score == 0.6 for r in rows)


def test_a_bridge_failure_names_its_cause_without_the_key() -> None:
    exc = RuntimeError("401 from https://judge.example: key sk-secret\nis invalid")
    assert failure(exc, "sk-secret") == "RuntimeError: 401 from https://judge.example: key [redacted] is invalid"


def test_the_judge_interpreter_is_launched_through_its_venv_link(tmp_path, monkeypatch):
    """2026-11-17: resolving `.venv/bin/python` launched the base interpreter, which never reads the venv's
    `pyvenv.cfg`, so every Online-Mind2Web judgment failed on `No module named 'openai'`."""
    link = tmp_path / ".venv" / "bin" / "python"
    link.parent.mkdir(parents=True)
    link.symlink_to(sys.executable)
    monkeypatch.setenv("PARALLAX_OFFICIAL_ONLINE_MIND2WEB_ROOT", str(tmp_path))
    monkeypatch.delenv("PARALLAX_OFFICIAL_ONLINE_MIND2WEB_JUDGE_PYTHON", raising=False)
    monkeypatch.delenv("PARALLAX_OFFICIAL_JUDGE_PYTHON", raising=False)
    request = SimpleNamespace(judge_config=JudgeConfig(base_url="https://judge.invalid/v1", api_key="test"))
    config = official._config(request, official.MIND2WEB_SPEC)
    assert config.python == tmp_path.resolve() / ".venv" / "bin" / "python"
    assert config.python.is_symlink()


def test_the_bridge_writes_only_its_result_to_stdout_when_the_upstream_judge_prints(monkeypatch, capsys):
    def judge(request):
        print("Error processing response: list index out of range")
        return {"passed": False}

    monkeypatch.setattr(official_bridge, "_root", lambda request: None)
    monkeypatch.setattr(official_bridge, "_meter", lambda calls, forbidden: None)
    monkeypatch.setattr(official_bridge, "_judge_mind2web", judge)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"operation": "judge", "suite": "online-mind2web"})))
    official_bridge.main()
    out = capsys.readouterr()
    assert json.loads(out.out) == {"passed": False, "calls": []}
    assert "Error processing response" in out.err


def test_the_upstream_checkout_shadows_the_bridges_own_modules(tmp_path):
    """BU Bench's `import judge` must load the checkout's `judge.py`, not Parallax's, even when an editable install
    already lists the checkout after the bridge's own directory."""
    here = str(Path(official_bridge.__file__).parent)
    path = official_bridge._import_path(tmp_path, [here, "/usr/lib/python3.12", str(tmp_path)])
    assert path == [str(tmp_path / "src"), str(tmp_path), "/usr/lib/python3.12"]


def _webjudge(monkeypatch, finish_reason: str) -> list[dict[str, object]]:
    """Stand-ins for the pinned WebJudge checkout and the OpenAI SDK, recording each judge request the bridge sends."""
    sent: list[dict[str, object]] = []

    def create(**kwargs):
        sent.append(kwargs)
        message = SimpleNamespace(content="Thoughts: done. Status: success")
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish_reason, message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    async def evaluate(task, actions, screenshots, model, threshold):
        return [{"role": "user", "content": task}], "", "", None, None

    utils = SimpleNamespace(
        OpenaiEngine=lambda model, api_key: SimpleNamespace(model=model),
        extract_predication=lambda response, mode: 1,
    )
    monkeypatch.setitem(sys.modules, "methods.webjudge_online_mind2web",
                        SimpleNamespace(WebJudge_Online_Mind2Web_eval=evaluate))  # fmt: skip
    monkeypatch.setitem(sys.modules, "utils", utils)
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **_: client))
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    return sent


def _mind2web_request(tmp_path, model: str = "deepseek/deepseek-v4.1-flash-1017") -> dict[str, object]:
    return {"task": "Complete the task", "actions": [], "screenshots": [], "artifact": str(tmp_path),
            "score_threshold": 3, "judge_model": model, "reasoning": "xhigh",
            "max_tokens": judging.FALLBACK_MAX_TOKENS, "sampling": judging.FALLBACK_SAMPLING.get(model, {}),
            "routing": {"provider": {"require_parameters": True}}}  # fmt: skip


@pytest.mark.parametrize("model", [*judging.FALLBACK_SAMPLING, "example/unpinned-judge"])
def test_every_mind2web_judge_model_gets_the_reply_budget_and_sampling_it_is_sent(monkeypatch, tmp_path, model):
    """2026-11-28: upstream's `generate` sends `max_tokens=512`, and only models named o1, o3, o4 or gpt-5 bypassed
    it. DeepSeek V4.1 Flash spent all 512 tokens reasoning before its "Status:" line on every failed trial of a
    10-task smoke, so 5 completed runs scored a silent fail. Each pinned model gets its own sampling fields: no GPT-6.1
    Terra host accepts `temperature`, and a model with none pinned is sent none."""
    sent = _webjudge(monkeypatch, "stop")
    result = official_bridge._judge_mind2web(_mind2web_request(tmp_path, model))
    assert result["passed"] is True
    assert sent and all(call["max_tokens"] == judging.FALLBACK_MAX_TOKENS for call in sent)
    expected = {**judging.FALLBACK_SAMPLING.get(model, {}), "provider": {"require_parameters": True}}
    assert all(call["extra_body"] == expected for call in sent)
    assert all("reasoning_effort" not in call for call in sent)


def test_a_mind2web_judge_reply_cut_short_is_an_error_not_a_fail(monkeypatch, tmp_path):
    _webjudge(monkeypatch, "length")
    with pytest.raises(RuntimeError, match="no complete response"):
        official_bridge._judge_mind2web(_mind2web_request(tmp_path))


def test_a_mind2web_judge_identity_names_its_routing():
    # Verdicts served by differently pinned hosts are different judges and must not pool.
    pinned = JudgeConfig(base_url="https://openrouter.ai/api/v1", api_key="k", providers=("deepinfra",)).routing()
    unpinned = JudgeConfig(base_url="https://openrouter.ai/api/v1", api_key="k").routing()
    model = "deepseek/deepseek-v4.1-flash-1017"
    assert official._identity(official.MIND2WEB_SPEC, model, pinned) != official._identity(
        official.MIND2WEB_SPEC, model, unpinned
    )


def test_the_environment_judge_keeps_its_provider_pin_and_an_unroutable_pin_is_unavailable(monkeypatch, tmp_path):
    python = tmp_path / "python"
    python.touch()
    monkeypatch.setenv("PARALLAX_OFFICIAL_UPSTREAM_ROOT", str(tmp_path))
    monkeypatch.setenv("PARALLAX_OFFICIAL_JUDGE_PYTHON", str(python))
    monkeypatch.setenv("PARALLAX_JUDGE_API_KEY", "k")
    monkeypatch.setenv("PARALLAX_JUDGE_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("PARALLAX_JUDGE_PROVIDERS", "deepinfra")
    req = SimpleNamespace(judge_config=None)
    assert official._config(req, official.MIND2WEB_SPEC).routing["provider"]["only"] == ["deepinfra"]
    monkeypatch.setenv("PARALLAX_JUDGE_BASE_URL", "https://judge.invalid/v1")
    with pytest.raises(official.OfficialSuiteError):
        official._config(req, official.MIND2WEB_SPEC)


def test_a_mind2web_judge_identity_names_its_reply_budget_and_sampling():
    # Verdicts graded under upstream's 512-token cap failed reasoning replies; sharing an identity, they pooled.
    identity = official._identity(official.MIND2WEB_SPEC, "deepseek/deepseek-v4.1-flash-1017")
    assert f"max-tokens-{judging.FALLBACK_MAX_TOKENS}" in identity
    assert '"temperature":0' in identity
    assert "max-tokens" not in official._identity(official.BU_SPEC, "deepseek/deepseek-v4.1-flash-1017")
