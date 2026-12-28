"""Hermes, run by its own CLI inside the sandbox, with the model and the world served over Inspect's bridge."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

from inspect_ai.agent import Agent, AgentState, BridgedToolsSpec, agent, sandbox_agent_bridge
from inspect_ai.model import ChatMessage, ChatMessageAssistant, ChatMessageUser, ModelOutput
from inspect_ai.util import sandbox

from parallax.models import JsonObject
from parallax.scenario import Trial, TurnContext
from parallax.workspace import WORKSPACE

COMPOSE = Path(__file__).with_name("hermes.compose.yaml")
HOME = "/home/agent/.hermes"
MODEL = "inspect"  # the bridge's name for the model under test
SESSION = re.compile(r"^session_id: (\S+)$", re.MULTILINE)
LISTENING = """
import socket, sys, time
for _ in range(100):
    try: socket.create_connection(("127.0.0.1", int(sys.argv[1])), 1).close(); break
    except OSError: time.sleep(0.1)
else: sys.exit("the bridge never listened")
"""


def config(model_url: str, world_url: str, world_headers: dict[str, str]) -> JsonObject:
    return {
        "model": {"default": MODEL, "provider": "bridge"},
        "providers": {"bridge": {"base_url": model_url, "api_key": "bridge", "api_mode": "chat_completions"}},
        "agent": {"disabled_toolsets": ["web", "browser"]},
        # Deferred tools reach the world under a name it does not have, so every tool is offered up front.
        "tools": {"tool_search": {"enabled": "off"}},
        "security": {"tirith_enabled": False},  # its first-run warning lands on stdout, which is the answer
        "mcp_servers": {"world": {"url": world_url, "headers": dict(world_headers)}},
    }


def this_turn(messages: Sequence[ChatMessage], prompt: str) -> list[ChatMessage]:
    """What followed the turn's prompt. A resumed session sends its whole history to the model again."""
    asked = [i for i, m in enumerate(messages) if isinstance(m, ChatMessageUser) and prompt in m.text]
    return list(messages[asked[-1] + 1 :]) if asked else []


@asynccontextmanager
async def hermes(trial: Trial) -> AsyncGenerator[Agent]:
    session: str | None = None

    @agent(name="hermes")
    def product() -> Agent:
        async def execute(state: AgentState, turn: TurnContext) -> AgentState:
            nonlocal session
            if turn.new_session:
                session = None
            prompt = state.messages[-1].text.strip()  # as hermes sends it on, so the turn can be found again
            world = BridgedToolsSpec(name="world", tools=list(trial.tools), require_proposal=False)
            async with sandbox_agent_bridge(AgentState(messages=[]), bridged_tools=[world]) as bridge:
                server = bridge.mcp_server_configs[0]
                box = sandbox()
                ready = await box.exec(["python3", "-c", LISTENING, str(bridge.port)], timeout=60)
                if not ready.success:
                    raise RuntimeError(ready.stderr.strip())
                settings = config(f"http://localhost:{bridge.port}/v1", server.url, server.headers or {})
                await box.write_file(f"{HOME}/config.yaml", json.dumps(settings))  # JSON is YAML
                resume = ["--resume", session] if session else []
                done = await box.exec(
                    ["hermes", "chat", "-Q", "--yolo", "--source", "tool", "-m", MODEL, *resume, "-q", prompt],
                    cwd=WORKSPACE,
                    env={"HERMES_HOME": HOME},
                )
                found = SESSION.findall(done.stderr)
                if not done.success or not found:
                    said = f"{done.stderr}\n{done.stdout}".strip()[-2000:]  # it explains a refused request on stdout
                    raise RuntimeError(f"hermes exited {done.returncode}: {said}")
                session = found[-1]
                new = this_turn(bridge.state.messages, prompt)
            answer = done.stdout.strip()
            if not any(isinstance(m, ChatMessageAssistant) and m.text.strip() == answer for m in new):
                new.append(ChatMessageAssistant(content=answer))  # what the user was shown is always on record
            state.messages = [*state.messages, *new]
            state.output = ModelOutput.from_content(MODEL, answer)
            return state

        return execute

    yield product()
