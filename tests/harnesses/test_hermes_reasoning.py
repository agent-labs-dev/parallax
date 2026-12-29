"""The reasoning given back to a model behind Hermes, which needs no Hermes to test."""

from __future__ import annotations

import re

from inspect_ai.model import ContentReasoning, GenerateConfig, GenerateInput, ModelOutput, get_model
from parallax.agents.hermes import Reasoning


async def test_each_call_gets_its_own_reasoning_back_whatever_id_its_host_gave_it() -> None:
    model, asked = get_model("mockllm/model"), GenerateInput([], [], None, GenerateConfig())
    reasoning, sent = Reasoning(), []
    for step, call_id in enumerate(["call_0", "call_0", "functions.mail_search:0", "functions.mail_search:0"]):
        output = ModelOutput.for_tool_call("model", "search", {"step": step}, content="", tool_call_id=call_id)
        output.message.content = [ContentReasoning(reasoning=f"thought {step}")]
        message = (await reasoning.keep(model, output, asked)).message
        for call in message.tool_calls:
            call.id = re.sub(r"[^A-Za-z0-9_-]", "_", call.id)  # as hermes sends it back
        sent.append(message.model_copy(update={"content": ""}))
    assert len({m.tool_calls[0].id for m in sent}) == 4
    back = await reasoning.restore(model, sent, [], None, GenerateConfig())
    assert [m.content[0].reasoning for m in back.input] == [f"thought {n}" for n in range(4)]
