"""What is settled before a campaign spends: who can run which task, and what a model can cost."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import httpx
import pytest
from inspect_ai.model import GenerateConfig, get_model_info
from inspect_ai.tool import ToolInfo, ToolParam, ToolParams
from parallax import agents, plan
from parallax.models import Capability
from parallax.task import load_task

TASKS = Path(__file__).parent / "fixtures" / "tasks"
MODEL, JUDGE = "openrouter/some/agent", "some/judge"


def needing(*capabilities: Capability):
    task = load_task(TASKS / "mini-mail")
    return task.model_copy(update={"meta": task.meta.model_copy(update={"requires": capabilities})})


def test_a_task_one_side_cannot_attempt_is_run_by_neither():
    products = {"able": agents.load("hermes"), "unable": agents.Product(agents.load("oracle").open)}
    kept, left_out = plan.eligible([needing(Capability.MCP, Capability.SHELL)], products)
    assert kept == [] and list(left_out.values()) == ["unable has no shell"]
    kept, left_out = plan.eligible([needing(Capability.MCP)], products)
    assert len(kept) == 1 and not left_out


def test_a_task_on_the_seeds_clock_is_left_out():
    _, left_out = plan.eligible([needing(Capability.WORLD_CLOCK)], {"oracle": agents.load("oracle")})
    assert "real clock" in next(iter(left_out.values()))


def hosts(*pricing: dict) -> httpx.Client:
    body = {"data": {"endpoints": [{"provider_name": "one", "pricing": p} for p in pricing]}}
    return httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body)))


def test_a_model_costs_what_its_dearest_host_asks_at_its_dearest_hour():
    model = "openrouter/test/dearest"
    cheap = {"prompt": "0.0000001", "completion": "0.000001", "input_cache_read": "0.00000001", "discount": 0}
    peak = {"prompt": "0.0000002", "completion": "0.0000005", "overrides": [{"utc_start": 100, "prompt": "0.0000004"}]}
    plan.price(model, hosts(cheap, peak))
    info = get_model_info(model)
    assert info is not None and info.cost is not None
    assert info.cost.input == pytest.approx(0.4) and info.cost.output == pytest.approx(1.0)
    assert info.cost.input_cache_read == pytest.approx(0.4)  # a host that names no cache price charges the full one


@pytest.mark.parametrize(
    ("model", "pricing", "says"),
    [
        ("vendor/model", {"prompt": "0", "completion": "0"}, "no known price"),
        ("openrouter/test/per-request", {"prompt": "0", "completion": "0", "request": "0.01"}, "per request"),
    ],
)
def test_a_model_the_budget_cannot_hold_is_refused(model, pricing, says):
    with pytest.raises(ValueError, match=says):
        plan.price(model, hosts(pricing))


def test_a_harness_may_offer_a_tool_with_an_optional_argument(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "unused")
    arguments = ToolParams(properties={"q": ToolParam(type="string"), "n": ToolParam(type="integer")}, required=["q"])
    model = plan.agent("openrouter/some/model", GenerateConfig())
    [sent] = model.api.tools_to_openai([ToolInfo(name="find", description="Find", parameters=arguments)])
    assert sent["function"]["strict"] is False


@pytest.mark.parametrize("build", [lambda: plan.agent(MODEL, GenerateConfig()), lambda: plan.judges([JUDGE])[0]])
async def test_a_failed_request_is_sent_once_so_one_hold_covers_it(monkeypatch, build):
    """The HTTP client sends a refused request twice more by default, and the budget held one."""
    asked = []

    class Busy(BaseHTTPRequestHandler):
        def do_POST(self):
            asked.append(self.path)
            self.send_response(503)
            self.send_header("content-length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Busy) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        monkeypatch.setenv("OPENROUTER_API_KEY", "unused")
        monkeypatch.setenv("OPENROUTER_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
        with pytest.raises(Exception, match="InternalServerError"):
            await build().generate("hello", config=GenerateConfig(max_retries=0))
        server.shutdown()
    assert len(asked) == 1
