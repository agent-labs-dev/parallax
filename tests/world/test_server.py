"""World server over real MCP (in-process ASGI): tenancy, round trips."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from pathlib import Path

import httpx2
import pytest
from parallax import extensions
from parallax.models import WorldSeed
from parallax.task import load_task
from parallax.world.client import WorldClient
from parallax.world.core import World
from parallax.world.server import IDENTITY_PATH, WorldServer
from parallax.world.service import Service, tool
from pydantic import BaseModel, JsonValue
from starlette.applications import Starlette

URL = "http://sidecar:7801/mcp"  # a non-localhost Host header must be accepted


class AddArgs(BaseModel):
    text: str


class CountArgs(BaseModel):
    pass


class Notes(Service):
    name = "notes"
    tables = ("items",)

    @tool(mutates=True, additive=True, description="Add a note.")
    async def add(self, args: AddArgs) -> JsonValue:
        note_id = self.world.new_id("n")
        self.world.table("notes.items")[note_id] = {"id": note_id, "text": args.text}
        return {"id": note_id}

    @tool(mutates=False, description="Count the notes.")
    async def count(self, args: CountArgs) -> JsonValue:
        return len(self.world.table("notes.items"))


class JobArgs(BaseModel):
    title: str


class Scheduler(Service):
    name = "scheduler"
    tables = ("jobs",)

    @tool(mutates=True, description="Create a job.")
    async def create_job(self, args: JobArgs) -> JsonValue:
        job_id = self.world.new_id("job")
        self.world.table("scheduler.jobs")[job_id] = {"id": job_id, "title": args.title}
        return {"id": job_id}


def make_world() -> World:
    seed = WorldSeed.model_validate(
        {"now": "2026-06-03T09:00:00+01:00", "user": {"name": "A", "email": "a@b.test", "timezone": "Europe/London"}}
    )
    return World(seed, ["notes", "scheduler"], [], registry={"notes": Notes, "scheduler": Scheduler})


@contextlib.asynccontextmanager
async def running(server: WorldServer) -> AsyncIterator[Starlette]:
    # Entered inside each test (not an async fixture): the MCP session manager's task
    # group must be exited by the task that entered it.
    application = server.app()
    async with application.router.lifespan_context(application):
        yield application


def mcp_client(app: Starlette, token: str) -> WorldClient:
    return WorldClient(URL, token, transport=httpx2.ASGITransport(app=app))


async def test_mcp_round_trip() -> None:
    server = WorldServer()
    async with running(server) as app:
        await _test_mcp_round_trip(server, app)


async def _test_mcp_round_trip(server: WorldServer, app: Starlette) -> None:
    world = make_world()
    token = server.register(world)
    async with mcp_client(app, token) as client:
        # Each classification crosses MCP as an annotation and reads back unchanged.
        kinds = {spec.name: (spec.mutates, spec.additive) for spec in await client.list_tools()}
        assert kinds == {
            "notes_add": (True, True),
            "notes_count": (False, False),
            "scheduler_create_job": (True, False),
        }
        assert await client.call("notes_add", {"text": "hi"}) == (True, {"id": "n1"})
        ok, result = await client.call("notes_add", {})
        assert not ok and isinstance(result, dict) and result["error"]
    # Outside a context manager each call opens its own session.
    assert (await mcp_client(app, token).call("notes_add", {"text": "again"}))[0]
    assert [c.ok for c in world.evidence().calls] == [True, False, True]


async def test_each_app_path_serves_only_its_own_tools() -> None:
    server = WorldServer()
    async with running(server) as app:
        world = make_world()
        token = server.register(world)
        notes = WorldClient(f"{URL}/notes", token, transport=httpx2.ASGITransport(app=app))
        async with notes as client:
            assert {spec.name for spec in await client.list_tools()} == {"notes_add", "notes_count"}
            assert await client.call("notes_add", {"text": "hi"}) == (True, {"id": "n1"})
            ok, result = await client.call("scheduler_create_job", {"title": "x"})
            assert not ok and isinstance(result, dict) and result["error"] == "not_found"
        # A refused cross-app call never reaches the world.
        assert [c.tool for c in world.evidence().calls] == ["notes_add"]
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app)) as raw:
            missing = await raw.post(
                f"{URL}/mail",
                headers={"Authorization": f"Bearer {token}"},
                json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            )
            assert missing.status_code == 404


async def test_tokens_isolate_worlds() -> None:
    server = WorldServer()
    async with running(server) as app:
        await _test_tokens_isolate_worlds(server, app)


async def _test_tokens_isolate_worlds(server: WorldServer, app: Starlette) -> None:
    first, second = make_world(), make_world()
    token_a = server.register(first)
    server.register(second)
    await mcp_client(app, token_a).call("notes_add", {"text": "only in a"})
    assert len(first.evidence().calls) == 1
    assert second.evidence().calls == ()
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app)) as raw:
        for headers in ({"Authorization": "Bearer wrong"}, {}):
            response = await raw.post(URL, headers=headers, json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
            assert response.status_code == 401


async def test_a_trial_learns_which_server_it_reached_until_its_world_is_gone() -> None:
    server = WorldServer()
    token = server.register(make_world())
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=server.app()), base_url="http://sidecar") as http:

        async def ask(token: str) -> httpx2.Response:
            return await http.get(IDENTITY_PATH, headers={"Authorization": f"Bearer {token}"})

        assert (await ask("wrong")).status_code == 401
        assert (await ask(token)).json()["server"]
        server.unregister(token)
        assert (await ask(token)).status_code == 401


@pytest.mark.parametrize(("defaults", "mcp"), [(False, True), (True, True), (True, False)])
def test_default_services_need_both_the_mcp_requirement_and_the_extensions_leave(monkeypatch, defaults, mcp) -> None:
    monkeypatch.setattr(extensions, "default_services", lambda task: defaults)
    task = load_task(Path(__file__).parents[1] / "core" / "fixtures" / "tasks" / "mini-mail")
    requires = task.meta.requires if mcp else frozenset()
    world = task.world.model_copy(update={"services": {}})
    meta = task.meta.model_copy(update={"requires": requires, "services": ("mail",)})
    names = {s.name for s in World.for_task(task.model_copy(update={"meta": meta, "world": world})).specs()}
    assert "mail_send" in names  # the task's explicitly declared service
    assert ("chat_post_message" in names) is ("user_whoami" in names) is (defaults and mcp)
