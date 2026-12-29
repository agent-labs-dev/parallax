"""Which judges are asked, through which hosts, and how their replies become a decision."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import anyio
import pytest
from inspect_ai.model import get_model
from parallax import judge
from parallax.plan import judges


def test_the_panel_is_the_one_named_then_the_environments_then_the_default(monkeypatch):
    monkeypatch.delenv(judge.MODELS_ENV, raising=False)
    assert judge.panel_models() == (judge.DEFAULT_MODEL,)
    monkeypatch.setenv(judge.MODELS_ENV, "a/x, b/y")
    assert judge.panel_models() == ("a/x", "b/y")
    assert judge.panel_models("c/z") == ("c/z",)


def test_judges_are_served_only_by_hosts_that_enforce_the_reply(monkeypatch):
    monkeypatch.delenv(judge.PROVIDERS_ENV, raising=False)
    assert judge.routing() == {"require_parameters": True, "ignore": ["OpenInference", "Anyscale", "Relace"]}
    monkeypatch.setenv(judge.PROVIDERS_ENV, "deepinfra, fireworks")
    hosts = ["deepinfra", "fireworks"]
    assert judge.routing() == {"require_parameters": True, "only": hosts, "order": hosts, "allow_fallbacks": False}


def test_a_judge_is_sent_only_the_sampling_fields_its_hosts_accept():
    """2026-11-17: every GPT-6.1 Terra call failed, because `temperature` reached a model no host serves it for."""
    terra, flash = (judge.settings(get_model(f"mockllm/{m}")) for m in ("openai/gpt-6.1-terra", judge.DEFAULT_MODEL))
    assert (terra.temperature, terra.reasoning_effort) == (None, "medium")
    assert (flash.temperature, flash.reasoning_effort) == (0, None)


@pytest.mark.parametrize("asked", [["q1"], ["q1", "q1"], ["q1", "q2", "q3"]])
def test_a_reply_must_answer_every_question_exactly_once(asked):
    reply = json.dumps({"items": [{"q": q, "why": "", "yes": True} for q in asked]})
    with pytest.raises(ValueError, match="expected"):
        judge.parse_reply(reply, {"q1": "?", "q2": "?"})


def test_a_judge_and_an_agent_from_one_maker_are_recognised():
    assert judge.vendor("openrouter/deepseek/deepseek-v4.1-flash-1017") == judge.vendor("deepseek/other") == "deepseek"


def test_pinning_the_judges_hosts_changes_who_judged(monkeypatch):
    """Verdicts from other hosts are not pooled, so a comparison must see that they differ."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "none")
    monkeypatch.setattr(judge, "panel", lambda: judges(["a/x"]))
    monkeypatch.delenv(judge.PROVIDERS_ENV, raising=False)
    anywhere = judge.identity()
    monkeypatch.setenv(judge.PROVIDERS_ENV, "deepinfra")
    assert judge.identity() != anywhere


async def test_a_judge_that_is_always_refused_is_given_up_on(monkeypatch):
    """A rate-limited judge held its trial open for ever, since nothing bounds the time after the agent."""
    asked = []

    class Limited(BaseHTTPRequestHandler):
        def do_POST(self):
            asked.append(self.path)
            self.send_response(429)
            self.send_header("content-length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    monkeypatch.setattr(judge, "GIVE_UP_S", 2)
    with ThreadingHTTPServer(("127.0.0.1", 0), Limited) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        monkeypatch.setenv("OPENROUTER_API_KEY", "unused")
        monkeypatch.setenv("OPENROUTER_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
        with anyio.fail_after(30):
            answered, (call,) = await judge.ask_one(judges(["some/limited"])[0], {}, {"q": "?"})
        server.shutdown()
    assert answered is None and "RateLimitError" in (call.error or "")
    assert len(asked) == 2
