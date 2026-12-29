"""Serve seeded worlds over HTTP to a product that runs outside Inspect's process and sandboxes.

One listener serves every trial at once, because a tunnel leads to one port. Each trial's world answers only to its own
token, and stops answering when the trial ends.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import socket
import time
from collections.abc import AsyncGenerator, Generator
from dataclasses import dataclass

import anyio
import httpx
import uvicorn
from starlette.types import ASGIApp

from parallax.world.core import World
from parallax.world.server import WorldServer

PUBLIC_URL = "PARALLAX_WORLD_PUBLIC_URL"  # where a product on another machine reaches this one's listener
PORT = "PARALLAX_WORLD_PORT"  # the port that URL leads to


class HostingError(RuntimeError):
    """The world cannot be served, or cannot be reached where it was said to be."""


class _QuietServer(uvicorn.Server):
    # The run owns Ctrl-C; an embedded server must not swallow it.
    @contextlib.contextmanager
    def capture_signals(self) -> Generator[None]:
        yield


@dataclass
class Embedded:
    server: _QuietServer
    task: asyncio.Task[None]
    port: int

    async def stop(self) -> None:
        self.server.should_exit = True
        with contextlib.suppress(asyncio.CancelledError):
            await self.task


async def serve_embedded(app: ASGIApp, host: str, port: int = 0) -> Embedded:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((host, port))
    except OSError as exc:
        sock.close()
        raise HostingError(f"cannot serve on {host}:{port} (is the port taken?): {exc.strerror}") from exc
    port = int(sock.getsockname()[1])
    server = _QuietServer(uvicorn.Config(app, log_level="warning", lifespan="on"))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    while not server.started:
        if task.done():
            task.result()
            raise HostingError(f"embedded server on {host}:{port} exited during startup")
        await asyncio.sleep(0.01)
    return Embedded(server=server, task=task, port=port)


def world_bind_host(public_url: str | None) -> str:
    return "0.0.0.0" if public_url else "127.0.0.1"


def advertised_world_mcp_url(public_url: str | None, world_local: str) -> str:
    return f"{public_url.rstrip('/')}/mcp" if public_url is not None else f"{world_local.rstrip('/')}/mcp"


PUBLIC_WORLD_WAIT_S = 60.0  # a fresh quick tunnel's hostname can take some seconds to resolve


async def check_public_world(
    public_url: str, world_local: str, *, token: str | None = None, nonce: str | None = None
) -> None:
    """The public URL must reach this run's world server: its `/mcp` answers exactly as the local one.
    A tunnel routed elsewhere would otherwise hand every remote trial an empty world."""
    path = "/_identity" if token is not None else "/mcp"
    public = f"{public_url.rstrip('/')}{path}"
    headers = {"Authorization": f"Bearer {token}"} if token is not None else {}
    async with httpx.AsyncClient(timeout=10.0) as http:
        local = await http.get(f"{world_local}{path}", headers=headers)
        deadline = time.monotonic() + PUBLIC_WORLD_WAIT_S
        while True:
            try:
                seen = await http.get(public, headers=headers)
                same_identity = (
                    token is not None
                    and nonce is not None
                    and local.status_code == 200
                    and seen.status_code == 200
                    and local.json().get("nonce") == nonce
                    and seen.json().get("nonce") == nonce
                )
                if same_identity or (
                    token is None and (seen.status_code, seen.content) == (local.status_code, local.content)
                ):
                    return
                answer = f"HTTP {seen.status_code}"
            except httpx.TransportError as exc:
                answer = f"{type(exc).__name__}"
            if time.monotonic() > deadline:
                raise HostingError(f"the public world URL {public} does not reach this run's world server ({answer})")
            await asyncio.sleep(1.0)


@dataclass(frozen=True)
class Served:
    url: str  # streamable HTTP; `<url>/<service>` serves one app alone
    token: str


@dataclass
class Listener:
    server: WorldServer
    embedded: Embedded
    users: int = 0


_listener: Listener | None = None
_turnstile = anyio.Lock()


@contextlib.asynccontextmanager
async def served(world: World) -> AsyncGenerator[Served]:
    """`world` over HTTP while the block runs. The first trial in opens the listener and the last one out closes it."""
    global _listener
    public = os.environ.get(PUBLIC_URL) or None
    async with _turnstile:
        if _listener is None:
            server = WorldServer()
            _listener = Listener(
                server, await serve_embedded(server.app(), world_bind_host(public), int(os.environ.get(PORT) or 0))
            )
        listener = _listener
        listener.users += 1
    try:
        token, control = listener.server.register(world)
        try:
            local = f"http://127.0.0.1:{listener.embedded.port}"
            if public is not None:
                await check_public_world(public, local, token=token, nonce=listener.server.nonce_for(token))
            yield Served(advertised_world_mcp_url(public, local), token)
        finally:
            listener.server.unregister(control)
    finally:
        with anyio.CancelScope(shield=True):
            async with _turnstile:
                listener.users -= 1
                if not listener.users:
                    _listener = None
                    await listener.embedded.stop()
