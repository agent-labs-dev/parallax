"""Hermes bridge contracts that need no container to test."""

from __future__ import annotations

import json
import re

import pytest
from inspect_ai.model import ContentReasoning, GenerateConfig, GenerateInput, ModelOutput, get_model
from inspect_ai.util import ExecResult
from parallax.agents.hermes import HermesResult, Reasoning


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


def test_a_crash_after_a_large_tool_result_keeps_the_process_error_and_omits_tool_output():
    event = json.dumps({"type": "tool_result", "output": "tool content " * 320})
    done = ExecResult(success=False, returncode=1, stdout=event, stderr="provider refused the request")
    with pytest.raises(RuntimeError, match="provider refused") as error:
        HermesResult.read(done)
    assert "tool content" not in str(error.value)


def test_a_failed_terminal_result_reports_its_error_even_if_the_process_exited_cleanly():
    event = {"type": "result", "exit_code": 1, "text": "", "session_id": "s", "error": "missing configuration"}
    with pytest.raises(RuntimeError, match="missing configuration"):
        HermesResult.read(ExecResult(success=True, returncode=0, stdout=json.dumps(event), stderr=""))
