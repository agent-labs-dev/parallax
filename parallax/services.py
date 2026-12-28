"""A run's world server and meter: embedded in the runner's process, or in the docker sidecar."""

from __future__ import annotations

import asyncio
import contextlib
import os
import secrets
import socket
import time
from collections.abc import AsyncGenerator, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, assert_never

import httpx
import uvicorn
from starlette.types import ASGIApp

from parallax.box import BoxError, Sidecar
from parallax.egress import scoped_proxy
from parallax.harnesses.base import HarnessError
from parallax.lifecycle import finish_uncancelled
from parallax.meter import MeterClient, upstreams_from_env
from parallax.meter import app as meter_app
from parallax.models import Isolation, Task
from parallax.world.client import ControlClient, admin_register
from parallax.world.core import World
from parallax.world.server import WorldServer


class _QuietServer(uvicorn.Server):
    # The runner owns Ctrl-C; an embedded server must not swallow it.
    @contextlib.contextmanager
    def capture_signals(self) -> Generator[None]:
        yield


@dataclass
class _Embedded:
    server: _QuietServer
    task: asyncio.Task[None]
    port: int

    async def stop(self) -> None:
        self.server.should_exit = True
        with contextlib.suppress(asyncio.CancelledError):
            await self.task


async def serve_embedded(app: ASGIApp, host: str, port: int = 0) -> _Embedded:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((host, port))
    except OSError as exc:
        sock.close()
        raise BoxError(f"cannot serve on {host}:{port} (is the port taken?): {exc.strerror}") from exc
    port = int(sock.getsockname()[1])
    server = _QuietServer(uvicorn.Config(app, log_level="warning", lifespan="on"))
    embedded = _Embedded(server=server, task=asyncio.create_task(server.serve(sockets=[sock])), port=port)
    try:
        while not server.started:
            if embedded.task.done():
                embedded.task.result()
                raise BoxError(f"embedded server on {host}:{port} exited during startup")
            await asyncio.sleep(0.01)
    except BaseException:  # a cancel too: nobody else holds the server yet
        try:
            await finish_uncancelled(embedded.stop())
        finally:
            sock.close()
        raise
    return embedded


def world_bind_host(public_url: str | None) -> str:
    return "0.0.0.0" if public_url else "127.0.0.1"


def advertised_world_mcp_url(public_url: str | None, world_local: str) -> str:
    return f"{public_url.rstrip('/')}/mcp" if public_url is not None else f"{world_local.rstrip('/')}/mcp"


@dataclass
class Services:
    """The run's world server and (when any harness is metered) its meter, wherever isolation puts them."""

    isolation: Isolation
    public_url: str | None
    need_meter: bool
    run_id: str
    egress_hosts: tuple[str, ...] = ()  # what every box's proxy reaches: the model endpoints
    harness_egress: Mapping[str, tuple[str, ...]] = field(default_factory=dict)  # harness: its own egress_hosts
    world_port: int | None = None
    world_admin: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    meter_admin: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    world_local: str = ""  # runner-side base URL of the world server
    world_internal: str = ""  # MCP URL as a docker box sees it
    meter_local: str | None = None
    meter_internal: str | None = None
    egress_internal: str = ""  # the docker sidecar's proxy to the model endpoints, as a docker box sees it
    network: str | None = None
    _server: WorldServer | None = None
    _sidecar: Sidecar | None = None
    _egress_credentials: dict[str, str] = field(default_factory=dict)  # harness: its proxy credential
    _embedded: list[_Embedded] = field(default_factory=list)

    async def start(self) -> None:
        match self.isolation:
            case Isolation.DOCKER:
                self._egress_credentials = {
                    harness: secrets.token_urlsafe(24) for harness, hosts in self.harness_egress.items() if hosts
                }
                self._sidecar = Sidecar(
                    self.world_admin, self.meter_admin, self.egress_hosts,
                    {self._egress_credentials[harness]: self.harness_egress[harness] for harness in self._egress_credentials},
                )  # fmt: skip
                urls = await self._sidecar.up(self.run_id)
                self.network = self._sidecar.network
                self.world_local = urls.world_host.removesuffix("/mcp")
                self.world_internal = urls.world_internal
                self.meter_local, self.meter_internal = urls.meter_host, urls.meter_internal
                self.egress_internal = urls.egress_internal
            case Isolation.HOST | Isolation.REMOTE:
                await self._start_embedded()
            case _:
                assert_never(self.isolation)

    async def _start_embedded(self) -> None:
        self._server = WorldServer(admin_token=self.world_admin)
        world, _url = await self.serve_embedded_world(self._server.app(), self.world_port or 0)
        self._embedded.append(world)
        self.world_local = f"http://127.0.0.1:{world.port}"
        if self.need_meter:
            meter = await serve_embedded(meter_app(self.meter_admin, upstreams_from_env(os.environ)), "127.0.0.1")
            self._embedded.append(meter)
            self.meter_local = self.meter_internal = f"http://127.0.0.1:{meter.port}"

    async def serve_embedded_world(self, app: ASGIApp, port: int = 0) -> tuple[_Embedded, str]:
        """Serve a world app with the public bind, URL and reachability contract for this run."""
        embedded = await serve_embedded(app, world_bind_host(self.public_url), port)
        local = f"http://127.0.0.1:{embedded.port}"
        if self.public_url is not None:
            try:
                await check_public_world(self.public_url, local)
            except BaseException:  # the caller never gets the server, so it cannot stop it
                await finish_uncancelled(embedded.stop())
                raise
        return embedded, advertised_world_mcp_url(self.public_url, local)

    async def stop(self) -> None:
        # The stack unwinds newest first and runs every callback, even after one raises.
        async with contextlib.AsyncExitStack() as teardown:
            if self._sidecar is not None:
                teardown.push_async_callback(self._sidecar.down)
                self._sidecar = None
            for embedded in self._embedded:
                teardown.push_async_callback(embedded.stop)
            self._embedded.clear()

    async def register(self, task: Task) -> tuple[str, str]:
        if self._server is not None:
            return self._server.register(World.for_task(task))
        # The sidecar cannot see the host's task directories, so the loaded task travels whole.
        reg = await admin_register(self.world_local, self.world_admin, task)
        return reg.token, reg.control_token

    async def register_tau2(self, backend: Any) -> tuple[str, str, str] | None:
        """Register a tau2 backend on the listener the public URL already reaches."""
        if self._server is None:
            return None
        token, control_token, nonce = self._server.register_backend(backend)
        try:
            if self.public_url is not None:
                await check_public_world(self.public_url, self.world_local, token=token, nonce=nonce)
        except BaseException:
            self._server.unregister(control_token)
            raise
        url = advertised_world_mcp_url(self.public_url, self.world_local)
        return token, control_token, url

    def unregister_backend(self, control_token: str) -> None:
        if self._server is not None:
            self._server.unregister(control_token)

    def control(self, control_token: str) -> ControlClient:
        return ControlClient(self.world_local, control_token)

    def mcp_url(self, harness_isolation: Isolation, box_isolation: Isolation, *, uses_world: bool = True) -> str:
        """`uses_world`: the task mounts the world (`Capability.MCP`). A remote product reaches it only at
        the public URL; a task that does not mount it (a platform task) needs none, and gets the box's."""
        if harness_isolation is Isolation.REMOTE and uses_world:
            if self.public_url is None:
                raise HarnessError("this harness reaches the world remotely: pass --world-public-url")
            return f"{self.public_url.rstrip('/')}/mcp"
        match box_isolation:
            case Isolation.DOCKER:
                return self.world_internal
            case Isolation.HOST | Isolation.REMOTE:
                return f"{self.world_local}/mcp"
            case _:
                assert_never(box_isolation)

    def egress_proxy(self, harness: str) -> str:
        """The sidecar's proxy as `harness`'s containers use it: the model endpoints, plus, under that harness's own
        credential, its declared `egress_hosts`, never another harness's. Only a docker isolation run's containers
        ask for it, and that run has started the sidecar."""
        credential = self._egress_credentials.get(harness)
        return self.egress_internal if credential is None else scoped_proxy(self.egress_internal, credential)

    def meter_for_box(self, box_isolation: Isolation) -> str:
        url = self.meter_internal if box_isolation is Isolation.DOCKER else self.meter_local
        if url is None:
            raise BoxError("a metered harness needs the meter, which this run did not start")
        return url

    def meter_client(self) -> MeterClient:
        if self.meter_local is None:
            raise BoxError("a metered harness needs the meter, which this run did not start")
        return MeterClient(self.meter_local, self.meter_admin)

    async def trial_network(self, trial_id: str) -> str:
        if self._sidecar is None:
            raise BoxError("no-network TB2 tasks need the Docker sidecar network")
        return await self._sidecar.trial_network(trial_id)

    async def remove_trial_network(self, network: str) -> None:
        if self._sidecar is not None:
            await self._sidecar.remove_trial_network(network)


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
                raise BoxError(f"--world-public-url {public} does not reach this run's world server ({answer})")
            await asyncio.sleep(1.0)


@contextlib.asynccontextmanager
async def services(
    isolation: Isolation,
    public_url: str | None,
    need_meter: bool,
    run_id: str,
    world_port: int | None = None,
    egress_hosts: Sequence[str] = (),
    harness_egress: Mapping[str, Sequence[str]] | None = None,
) -> AsyncGenerator[Services]:
    """`run_id` names the run's sidecar and network: unique per run, so two runs never tear down each other's."""
    svc = Services(
        isolation=isolation,
        public_url=public_url,
        need_meter=need_meter,
        run_id=run_id,
        world_port=world_port,
        egress_hosts=tuple(egress_hosts),
        harness_egress={harness: tuple(hosts) for harness, hosts in (harness_egress or {}).items()},
    )
    try:
        await svc.start()
        yield svc
    finally:
        await finish_uncancelled(svc.stop())  # a Ctrl-C landing mid-teardown would strand the run network
