"""A product outside Inspect: installed as an entry point, signed in as its own user, and served the world over HTTP."""

from __future__ import annotations

import asyncio
import itertools
import socket
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import anyio
import httpx
import pytest
from inspect_ai import eval as run_eval
from inspect_ai.agent import AgentState, agent
from inspect_ai.log import read_eval_log
from inspect_ai.model import ChatMessageAssistant, ModelOutput
from inspect_ai.scorer import Score, accuracy, scorer
from parallax import agents
from parallax.agents import Product, load
from parallax.scenario import ACCOUNT, evaluation, evidence, planned
from parallax.task import load_task
from parallax.world import hosting
from parallax.world.client import WorldClient
from parallax.world.core import World

TASK = Path(__file__).parent / "fixtures" / "tasks" / "mini-mail"
seen: list[hosting.Served] = []
numbers = itertools.count()
together = anyio.Event()


@asynccontextmanager
async def product(trial):
    """Knows only a URL and a token, as a product on another machine would."""
    trial.sign_in(f"user{next(numbers)}@product.test")
    async with hosting.served(trial.world) as endpoint:
        seen.append(endpoint)

        @agent
        def remote():
            async def execute(state: AgentState, turn) -> AgentState:
                if len(seen) == 2:
                    together.set()
                await together.wait()  # both trials are open on the one listener
                async with WorldClient(endpoint.url, endpoint.token) as world:
                    ok, me = await world.call("user_whoami", {})
                    assert ok
                    await world.call("mail_send", {"to": [me["email"]], "subject": "Vendor", "body": "Vendor B."})
                state.messages.append(ChatMessageAssistant(content="Sent."))
                state.output = ModelOutput.from_content("remote", "Sent.")
                return state

            return execute

        yield remote()


@scorer(metrics=[accuracy()])
def grading():
    async def score(state, target) -> Score:
        mail = [r for r in evidence(state).final.get("mail.sent", {}).values()]
        user = planned(state).world.user.email
        return Score(value=1, metadata={"to": [m["to"] for m in mail], "user": user})

    return score


def test_an_installed_product_works_in_its_own_world_over_http(tmp_path, monkeypatch):
    entry = SimpleNamespace(name="remote", value="a.package:PRODUCT", load=lambda: Product(product))
    monkeypatch.setattr(agents, "entry_points", lambda group: [entry])
    log = run_eval(
        evaluation([load_task(TASK)], load("remote").open, grading(), repeats=2),
        model="mockllm/model",
        log_dir=str(tmp_path),
        display="none",
    )[0]
    assert log.status == "success", log.error
    users = sorted(s.store[ACCOUNT] for s in log.samples)
    assert users == ["user0@product.test", "user1@product.test"]
    for s in log.samples:  # each trial's mail went only into its own world, and grading knows its user
        found = s.scores["grading"].metadata
        assert found == {"to": [[s.store[ACCOUNT]]], "user": s.store[ACCOUNT]}
    assert len({e.url for e in seen}) == 1 and len({e.token for e in seen}) == 2
    with pytest.raises(httpx.ConnectError):
        httpx.get(seen[0].url)
    with zipfile.ZipFile(log.location) as saved:
        kept = b"".join(saved.read(n) for n in saved.namelist())
    assert not any(e.token.encode() in kept for e in seen)
    assert read_eval_log(log.location).samples


async def test_a_public_url_that_leads_elsewhere_is_refused_and_closes_the_listener(monkeypatch):
    from starlette.applications import Starlette

    monkeypatch.setattr(hosting, "PUBLIC_WORLD_WAIT_S", 0.0)
    elsewhere = await hosting.serve_embedded(Starlette(), "127.0.0.1")
    monkeypatch.setenv(hosting.PUBLIC_URL, f"http://127.0.0.1:{elsewhere.port}")
    try:
        with pytest.raises(hosting.HostingError, match="does not reach"):
            async with hosting.served(World.for_task(load_task(TASK))):
                pass
    finally:
        await elsewhere.stop()
    assert hosting._listener is None


@pytest.mark.parametrize("when", ["starting", "stopping"])
async def test_a_cancelled_listener_gives_its_port_back(when):
    from starlette.applications import Starlette

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    if when == "starting":
        task = asyncio.create_task(hosting.serve_embedded(Starlette(), "127.0.0.1", port))
    else:
        task = asyncio.create_task((await hosting.serve_embedded(Starlette(), "127.0.0.1", port)).stop())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with socket.socket() as probe:
        assert probe.connect_ex(("127.0.0.1", port)) != 0


def test_an_entry_point_that_is_not_a_product_or_not_installed_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="0 installed packages"):
        load("nowhere")
    entry = SimpleNamespace(name="other", value="pkg:thing", load=object)
    monkeypatch.setattr(agents, "entry_points", lambda group: [entry])
    with pytest.raises(ValueError, match="not a parallax.agents.Product"):
        load("other")


def test_two_packages_naming_one_harness_are_refused(monkeypatch):
    entry = SimpleNamespace(name="other", value="pkg:thing", load=object)
    monkeypatch.setattr(agents, "entry_points", lambda group: [entry, entry])
    with pytest.raises(ValueError, match="2 installed packages"):
        load("other")


async def test_the_world_is_served_on_the_port_asked_for_or_not_at_all(monkeypatch):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        monkeypatch.setenv(hosting.PORT, str(port))
        with pytest.raises(hosting.HostingError, match="is the port taken"):
            async with hosting.served(World.for_task(load_task(TASK))):
                pass
    async with hosting.served(World.for_task(load_task(TASK))) as world:
        assert f":{port}/" in world.url
