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
from parallax.world.server import IDENTITY_PATH, MCP_PATH, WorldServer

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
        """Close the listener, however often the caller is cancelled meanwhile: a kept port blocks the next trial."""
        closing, cancelled = asyncio.create_task(self._close()), None
        while not closing.done():
            try:
                await asyncio.shield(closing)
            except asyncio.CancelledError as exc:
                cancelled = exc
        if cancelled:
            raise cancelled

    async def _close(self) -> None:
        while not (self.server.started or self.task.done()):  # uvicorn told to exit while starting leaves the port open
            await asyncio.sleep(0.01)
        self.server.should_exit = True
        await asyncio.wait([self.task])


async def serve_embedded(app: ASGIApp, host: str, port: int = 0) -> Embedded:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((host, port))
    except OSError as exc:
        sock.close()
        raise HostingError(f"cannot serve on {host}:{port} (is the port taken?): {exc.strerror}") from exc
    port = int(sock.getsockname()[1])
    server = _QuietServer(uvicorn.Config(app, log_level="warning", lifespan="on", timeout_graceful_shutdown=5))
    embedded = Embedded(server=server, task=asyncio.create_task(server.serve(sockets=[sock])), port=port)
    try:
        while not server.started:
            if embedded.task.done():
                embedded.task.result()
                raise HostingError(f"embedded server on {host}:{port} exited during startup")
            await asyncio.sleep(0.01)
    except BaseException:
        await embedded.stop()
        raise
    return embedded


PUBLIC_WORLD_WAIT_S = 60.0  # a fresh quick tunnel's hostname can take some seconds to resolve


async def check_public_world(public: str, local: str, token: str) -> None:
    """The public URL must reach this run's world server: a tunnel routed elsewhere would otherwise hand every remote
    trial a world nobody reads."""
    headers = {"Authorization": f"Bearer {token}"}
    async with httpx.AsyncClient(timeout=10.0, headers=headers) as http:
        ours = (await http.get(f"{local}{IDENTITY_PATH}")).raise_for_status().content
        deadline = time.monotonic() + PUBLIC_WORLD_WAIT_S
        while True:
            try:
                seen = await http.get(f"{public}{IDENTITY_PATH}")
                if seen.content == ours:
                    return
                answer = f"HTTP {seen.status_code}"
            except httpx.TransportError as exc:
                answer = type(exc).__name__
            if time.monotonic() > deadline:
                raise HostingError(f"{PUBLIC_URL}={public} does not reach this run's world server ({answer})")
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
    public = os.environ.get(PUBLIC_URL, "").rstrip("/")
    async with _turnstile:
        if _listener is None:
            server = WorldServer()
            host = "0.0.0.0" if public else "127.0.0.1"
            _listener = Listener(server, await serve_embedded(server.app(), host, int(os.environ.get(PORT) or 0)))
        listener = _listener
        listener.users += 1
    try:
        token = listener.server.register(world)
        try:
            base = f"http://127.0.0.1:{listener.embedded.port}"
            if public:
                await check_public_world(public, base, token)
            yield Served(f"{public or base}{MCP_PATH}", token)
        finally:
            listener.server.unregister(token)
    finally:
        with anyio.CancelScope(shield=True):
            async with _turnstile:
                listener.users -= 1
                if not listener.users:
                    _listener = None
                    await listener.embedded.stop()
