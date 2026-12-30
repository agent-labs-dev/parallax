"""Hermes, run by its own CLI inside the sandbox, with the model and the world served over Inspect's bridge."""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from inspect_ai.agent import Agent, AgentState, BridgedToolsSpec, agent, sandbox_agent_bridge
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageUser,
    ContentReasoning,
    ContentText,
    GenerateConfig,
    GenerateInput,
    Model,
    ModelOutput,
    get_model,
)
from inspect_ai.tool import ToolChoice, ToolInfo
from inspect_ai.util import ExecResult, sandbox
from pydantic import BaseModel, ValidationError

from parallax.models import JsonObject
from parallax.scenario import Trial, TurnContext
from parallax.workspace import WORKSPACE

COMPOSE = Path(__file__).with_name("hermes.compose.yaml")
HOME = "/home/agent/.hermes"
# get_default_model_for_provider("openrouter") in the pinned image, needed before the sandbox starts to price calls.
DEFAULT_MODEL = "openrouter/z-ai/glm-5.3"
CALL_ID = re.compile(r"[A-Za-z0-9_-]+")  # hermes rewrites any other character when it sends a call back
LISTENING = """
import socket, sys, time
for _ in range(100):
    try: socket.create_connection(("127.0.0.1", int(sys.argv[1])), 1).close(); break
    except OSError: time.sleep(0.1)
else: sys.exit("the bridge never listened")
"""


class HermesResult(BaseModel):
    """The terminal stream-json event. Plain quiet output can still include tool previews."""

    type: Literal["result"]
    exit_code: int
    session_id: str
    text: str
    error: str = ""

    @classmethod
    def read(cls, done: ExecResult[str]) -> HermesResult:
        # Parse the terminal line alone. A crash can leave untrusted tool output as the last event.
        try:
            result = cls.model_validate_json(done.stdout.rstrip().rpartition("\n")[2])
        except ValidationError:
            result = None
        if done.success and result and result.exit_code == 0 and result.session_id:
            return result
        if result is None:
            detail = "no terminal result"
        elif not result.session_id and not result.error:
            detail = "no session id"
        else:
            detail = result.error or f"result exit {result.exit_code}"
        raise RuntimeError(f"hermes exited {done.returncode}: {detail[:1000]}\n{done.stderr.strip()[-1000:]}")


def config(model: str, model_url: str, world_url: str, world_headers: dict[str, str]) -> JsonObject:
    return {
        # Streamed, the bridge's proxy leaves out sealed reasoning but still counts it, and hermes's client fails on the gap.
        "model": {"default": model, "provider": "bridge", "streaming": False},
        "providers": {"bridge": {"base_url": model_url, "api_key": "bridge", "api_mode": "anthropic_messages"}},
        "mcp_servers": {"world": {"url": world_url, "headers": dict(world_headers)}},
    }


def this_turn(messages: Sequence[ChatMessage], prompt: str) -> list[ChatMessage]:
    """What followed the turn's prompt. A resumed session sends its whole history to the model again."""
    asked = [i for i, m in enumerate(messages) if isinstance(m, ChatMessageUser) and prompt in m.text]
    return list(messages[asked[-1] + 1 :]) if asked else []


class Reasoning:
    """The reasoning behind each tool call, given back to the model that wrote it.

    Hermes returns it only to endpoints it knows, and the bridge is not one, so a reasoning model would start every step
    afresh.
    """

    def __init__(self) -> None:
        self.behind: dict[str, list[ContentReasoning]] = {}  # every call id of the trial

    async def keep(self, model: Model, output: ModelOutput, asked: GenerateInput) -> ModelOutput:
        content = output.message.content
        thought = [c for c in content if isinstance(c, ContentReasoning)] if isinstance(content, list) else []
        for call in output.message.tool_calls or []:
            # Some hosts repeat an id on every step, and the reasoning is found again by it.
            if call.id in self.behind or not CALL_ID.fullmatch(call.id):
                call.id = f"call_{uuid.uuid4().hex}"
            self.behind[call.id] = thought
        return output

    async def restore(
        self,
        model: Model,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice | None,
        config: GenerateConfig,
    ) -> GenerateInput:
        return GenerateInput([self._restored(m) for m in messages], tools, tool_choice, config)

    def _restored(self, message: ChatMessage) -> ChatMessage:
        if not isinstance(message, ChatMessageAssistant) or not message.tool_calls:
            return message
        said = [ContentText(text=message.content)] if isinstance(message.content, str) else message.content
        thought = self.behind.get(message.tool_calls[0].id, [])
        if not thought or any(isinstance(c, ContentReasoning) for c in said):
            return message
        return message.model_copy(update={"content": [*thought, *said]})


@asynccontextmanager
async def hermes(trial: Trial) -> AsyncGenerator[Agent]:
    session: str | None = None
    reasoning = Reasoning()  # for the whole trial, as a resumed session sends its earlier turns again

    @agent(name="hermes")
    def product() -> Agent:
        async def execute(state: AgentState, turn: TurnContext) -> AgentState:
            nonlocal session
            if turn.new_session:
                session = None
            prompt = state.messages[-1].text.strip()  # as hermes sends it on, so the turn can be found again
            world = BridgedToolsSpec(name="world", tools=list(trial.tools), require_proposal=False)
            async with sandbox_agent_bridge(
                AgentState(messages=[]),
                bridged_tools=[world],
                filter=reasoning.restore,
                response_filter=reasoning.keep,
            ) as bridge:
                server = bridge.mcp_server_configs[0]
                box = sandbox()
                ready = await box.exec(["python3", "-c", LISTENING, str(bridge.port)], timeout=60)
                if not ready.success:
                    raise RuntimeError(ready.stderr.strip())
                model = get_model().api.model_name  # Hermes tailors its prompts to the model it sees
                settings = config(model, f"http://localhost:{bridge.port}", server.url, server.headers or {})
                await box.write_file(f"{HOME}/config.yaml", json.dumps(settings))  # JSON is YAML
                resume = ["--resume", session] if session else []
                done = await box.exec(
                    ["hermes", "chat", "--format", "stream-json", *resume, "-q", prompt],
                    cwd=WORKSPACE,
                    env={"HERMES_HOME": HOME},
                )
                result = HermesResult.read(done)
                session = result.session_id
                new = this_turn(bridge.state.messages, prompt)
            answer = result.text.strip()
            if not any(isinstance(m, ChatMessageAssistant) and m.text.strip() == answer for m in new):
                new.append(ChatMessageAssistant(content=answer))  # what the user was shown is always on record
            state.messages = [*state.messages, *new]
            state.output = ModelOutput.from_content(model, answer)
            return state

        return execute

    yield product()
