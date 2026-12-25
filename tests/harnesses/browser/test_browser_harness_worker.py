from __future__ import annotations

import asyncio
import contextlib
import gzip
import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
import uvicorn
from parallax.harnesses.browser.browser_harness_worker import (
    AGENT_COMPONENT,
    Agent,
    Relay,
    Wire,
    agent_env,
    argv,
    billed,
    install_skill,
    parse_claude,
    parse_codex,
)
from parallax.models import Step, StepKind
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response, StreamingResponse
from starlette.routing import Route

FIXTURES = Path(__file__).with_name("fixtures")


def test_a_responses_stream_is_billed_what_openrouter_reports() -> None:
    bill = billed((FIXTURES / "openrouter-responses.sse").read_bytes(), "openai/gpt-6-luna", Wire.RESPONSES)
    assert (bill.cost_usd, bill.input, bill.output, bill.served) == (3.8e-06, 8, 6, "openai/gpt-6-luna")


def test_a_messages_stream_counts_cached_input_and_is_billed_what_openrouter_reports() -> None:
    bill = billed((FIXTURES / "openrouter-messages.sse").read_bytes(), "anthropic/claude-haiku-5.5", Wire.MESSAGES)
    assert bill.cost_usd is not None and bill.cost_usd > 0
    assert (bill.input, bill.output, bill.served) == (11, 14, "anthropic/claude-haiku-5.5")


def test_a_chat_completions_stream_counts_reasoning_and_is_billed_what_openrouter_reports() -> None:
    bill = billed((FIXTURES / "openrouter-chat.sse").read_bytes(), "meta/muse-ember", Wire.CHAT_COMPLETIONS)
    assert (bill.cost_usd, bill.input, bill.output, bill.reasoning, bill.served) == (
        9.4e-06,
        14,
        16,
        14,
        "meta/muse-ember",
    )


def test_a_generation_without_a_reported_cost_is_unpriced() -> None:
    bill = billed(b'{"usage":{"input_tokens":5,"output_tokens":1}}', "m", Wire.RESPONSES)
    assert bill.cost_usd is None
    relay = Relay(bills=[bill])
    assert relay.report()[1] == [{"component": AGENT_COMPONENT, "dollars": None}]


def test_codex_events_give_the_answer_and_each_shell_command() -> None:
    run = parse_codex((FIXTURES / "codex-exec.jsonl").read_text())
    assert (run.answer, run.finished) == ("done", True)
    assert [(step["name"], step["output"].strip(), step["ok"]) for step in run.steps] == [
        ("shell", "parallax-fixture", True)
    ]


def test_claude_code_events_give_the_answer_and_each_tool_call_with_its_result() -> None:
    run = parse_claude((FIXTURES / "claude-code-stream.jsonl").read_text())
    assert (run.answer, run.finished) == ("done", True)
    assert [(step["name"], step["args"]["command"], step["output"]) for step in run.steps] == [
        ("Bash", "echo parallax-fixture", "parallax-fixture")
    ]


async def test_a_report_taken_once_the_client_has_the_last_event_includes_that_generation() -> None:
    recorded = (FIXTURES / "openrouter-chat.sse").read_bytes()

    async def upstream(request: Request) -> StreamingResponse:
        async def events() -> AsyncIterator[bytes]:
            yield recorded
            await asyncio.sleep(0.3)  # the connection closes a moment after its last event

        return StreamingResponse(events(), media_type="text/event-stream")

    app = Starlette(routes=[Route("/api/v1/chat/completions", upstream, methods=["POST"])])
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    relay = Relay(upstream=f"http://127.0.0.1:{port}")
    try:
        async with relay.serving() as url, httpx.AsyncClient() as http:
            request = http.build_request("POST", f"{url}/api/v1/chat/completions", json={"model": "m", "stream": True})
            response = await http.send(request, stream=True)
            # An OpenAI client stops at `[DONE]`, which can reach it before the relay has recorded the bill.
            async for line in response.aiter_lines():
                if line == "data: [DONE]":
                    break
            await asyncio.wait_for(relay.settled(), 5)
            cost = relay.report()[1]
            await response.aclose()
    finally:
        server.should_exit = True
        await task
    assert cost == [{"component": "agent model", "dollars": 9.4e-06}]


async def test_a_call_the_client_gives_up_on_before_any_reply_is_still_in_the_report() -> None:
    entered, release = asyncio.Event(), asyncio.Event()
    body = b'{"model":"m","usage":{"prompt_tokens":5,"completion_tokens":1,"cost":0.02}}'

    async def upstream(request: Request) -> Response:
        entered.set()
        await release.wait()
        return Response(body, media_type="application/json")

    app = Starlette(routes=[Route("/api/v1/chat/completions", upstream, methods=["POST"])])
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    relay = Relay(upstream=f"http://127.0.0.1:{port}")
    try:
        async with relay.serving() as url, httpx.AsyncClient() as http:
            call = asyncio.create_task(http.post(f"{url}/api/v1/chat/completions", json={"model": "m"}))
            await asyncio.wait_for(entered.wait(), 5)
            # The worker's model timeout cancels its call while OpenRouter is still generating.
            call.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await call
            settled = asyncio.create_task(relay.settled())
            await asyncio.sleep(0.05)
            # Asserted after the relay stops: an assertion here would leave the upstream waiting on its release.
            pending = not settled.done()
            release.set()
            await asyncio.wait_for(settled, 5)
            cost = relay.report()[1]
    finally:
        server.should_exit = True
        await task
    assert pending, "the report did not wait for the call still being generated"
    assert cost == [{"component": "agent model", "dollars": 0.02}]


@pytest.mark.parametrize("compressed", [False, True], ids=["plain", "gzip"])
@pytest.mark.parametrize(
    ("path", "fixture", "wire"),
    [
        ("/api/v1/responses", "openrouter-responses.sse", Wire.RESPONSES),
        ("/api/v1/messages", "openrouter-messages.sse", Wire.MESSAGES),
        ("/api/v1/chat/completions", "openrouter-chat.sse", Wire.CHAT_COMPLETIONS),
    ],
)
async def test_the_relay_streams_a_generation_through_unchanged_and_keeps_its_bill(
    path: str, fixture: str, wire: Wire, compressed: bool
) -> None:
    recorded = (FIXTURES / fixture).read_bytes()
    seen: list[str | None] = []

    async def upstream(request: Request) -> Response:
        seen.append(request.headers.get("authorization"))
        if compressed:
            return Response(
                gzip.compress(recorded), media_type="text/event-stream", headers={"content-encoding": "gzip"}
            )
        return Response(recorded, media_type="text/event-stream")

    app = Starlette(routes=[Route(path, upstream, methods=["POST"])])
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    relay = Relay(upstream=f"http://127.0.0.1:{port}")
    try:
        async with relay.serving() as url, httpx.AsyncClient() as http:
            response = await http.post(
                f"{url}{path}", json={"model": "m", "stream": True}, headers={"authorization": "Bearer k"}
            )
            await relay.settled()
    finally:
        server.should_exit = True
        await task
    assert response.content == recorded
    assert seen == ["Bearer k"]
    assert relay.bills == [billed(recorded, "m", wire)]


@pytest.mark.parametrize(
    ("agent", "directory"),
    [(Agent.CODEX, ".agents/skills/agent-browser"), (Agent.CLAUDE_CODE, ".claude/skills/agent-browser")],
)
def test_a_skill_is_installed_under_its_own_name_where_the_agent_reads_skills(
    tmp_path: Path, agent: Agent, directory: str
) -> None:
    skill = tmp_path / "SKILL.md"
    skill.write_text("skill")
    install_skill(agent, tmp_path, skill, "agent-browser")
    assert (tmp_path / directory / "SKILL.md").read_text() == "skill"


def test_codex_runs_in_its_own_home_and_passes_its_environment_to_the_shell(tmp_path: Path) -> None:
    env = agent_env(
        Agent.CODEX, "m", "http://relay", {"OPENROUTER_API_KEY": "k", "AGENT_BROWSER_CDP": "ws://x"}, tmp_path
    )
    assert env["CODEX_HOME"] == str(tmp_path) and env["AGENT_BROWSER_CDP"] == "ws://x"
    assert 'shell_environment_policy.inherit="all"' in argv(Agent.CODEX, "codex", "m", "goal", "http://relay")


async def test_the_cli_is_detached_once_even_when_the_trial_is_interrupted(tmp_path: Path) -> None:
    from parallax.harnesses.browser.browser_harness_worker import Detach

    marks = tmp_path / "marks"
    detach = Detach(["sh", "-c", f"echo x >> {marks}"], {}, tmp_path)
    await detach()
    await detach()
    assert marks.read_text() == "x\n"


def test_a_claude_run_out_of_turns_is_not_a_failed_cli() -> None:
    ending = {"type": "result", "subtype": "error_max_turns", "is_error": True, "terminal_reason": "max_turns"}
    said = {"type": "assistant", "message": {"content": [{"type": "text", "text": "The price is $24."}]}}
    run = parse_claude("\n".join([json.dumps(said), json.dumps(ending)]))
    assert (run.out_of_turns, run.finished, run.error, run.answer) == (True, False, None, "The price is $24.")


def test_a_screenshot_tool_result_becomes_its_text() -> None:
    """Claude Code returns a screenshot as a list of blocks; a step's output is text, so the run still parses."""
    call = {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "shot.png"}}
    result = {
        "type": "tool_result",
        "tool_use_id": "t1",
        "content": [{"type": "image", "source": {"type": "base64", "data": "iVBO", "media_type": "image/png"}}],
    }
    stdout = "\n".join(
        json.dumps(event)
        for event in (
            {"type": "assistant", "message": {"content": [call]}},
            {"type": "user", "message": {"content": [result]}},
            {"type": "result", "subtype": "success", "result": "done"},
        )
    )
    run = parse_claude(stdout)
    assert run.finished and [step["output"] for step in run.steps] == [""]
    Step(turn=1, kind=StepKind.TOOL_CALL, name="Read", output=run.steps[0]["output"], t_ms=0)
