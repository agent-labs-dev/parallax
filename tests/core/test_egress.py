"""The sidecar's egress proxy tunnels only HTTPS to the model endpoints."""

from __future__ import annotations

import asyncio
import base64
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
from parallax import egress, runner
from parallax import services as services_module
from parallax.models import Isolation
from parallax.services import Services
from parallax.task import load_task

TASKS = Path(__file__).resolve().parents[2] / "tasks" / "core"


@pytest.mark.parametrize(
    ("host", "port", "ok"),
    [
        ("openrouter.ai", 443, True),
        ("api.OpenRouter.ai.", 443, True),
        ("openrouter.ai", 80, False),
        ("evilopenrouter.ai", 443, False),
        ("openrouter.ai.evil.example", 443, False),
        ("example.com", 443, False),
    ],
)
def test_only_the_model_endpoints_on_443_are_allowed(host: str, port: int, ok: bool) -> None:
    assert egress.allowed(host, port) is ok


async def test_a_refused_target_gets_403_and_a_plain_request_is_not_proxied() -> None:
    server = await asyncio.start_server(egress.handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        for request in (b"CONNECT example.com:443 HTTP/1.1\r\n\r\n", b"GET http://openrouter.ai/ HTTP/1.1\r\n\r\n"):
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(request)
            assert (await reader.readline()).startswith(b"HTTP/1.1 403")
            writer.close()
    finally:
        server.close()


def test_a_docker_box_gets_the_proxy_for_a_no_network_or_harness_launched_desktop_task_only() -> None:
    plain = load_task(TASKS / "files-desktop-fill-expense-form")
    assert plain.meta.desktop is not None
    assert not runner.box_egress(plain, Isolation.DOCKER)  # public: the internal network reaches only the sidecar
    assert runner.box_egress(plain.model_copy(update={"network": "no-network"}), Isolation.DOCKER)
    desktop = plain.meta.desktop.model_copy(update={"session": "hyprland", "launch_by": "harness"})
    harness = plain.model_copy(update={"meta": plain.meta.model_copy(update={"desktop": desktop})})
    assert runner.box_egress(harness, Isolation.DOCKER)
    assert not runner.box_egress(harness, Isolation.HOST)


def connect(host: str, credential: str | None = None) -> bytes:
    auth = (
        b""
        if credential is None
        else b"Proxy-Authorization: Basic " + base64.b64encode(f"{egress.PROXY_USER}:{credential}".encode()) + b"\r\n"
    )
    return f"CONNECT {host}:443 HTTP/1.1\r\nHost: {host}:443\r\n".encode() + auth + b"\r\n"


def test_a_harness_credential_adds_only_that_harness_hosts() -> None:
    allowlist = egress.Allowlist(("openrouter.ai",), {"cred-a": ("api.a.example",), "cred-b": ("api.b.example",)})
    assert egress.proxy_credential(connect("api.a.example", "cred-a")) == "cred-a"
    assert egress.proxy_credential(connect("api.a.example")) is None
    assert allowlist.for_credential(egress.proxy_credential(connect("x", "cred-a"))) == (
        "openrouter.ai",
        "api.a.example",
    )
    assert allowlist.for_credential(None) == ("openrouter.ai",)
    assert allowlist.for_credential("unknown") == ("openrouter.ai",)


async def test_another_harness_credential_is_refused_its_neighbours_host() -> None:
    allowlist = egress.Allowlist(("openrouter.ai",), {"cred-a": ("api.a.example",), "cred-b": ("api.b.example",)})
    server = await asyncio.start_server(partial(egress.handle, allowlist=allowlist), "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        for request, status in (
            (connect("api.a.example", "cred-b"), b"403"),
            (connect("api.a.example"), b"407"),  # git sends its credential only once challenged
            (connect("example.com"), b"403"),
        ):
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(request)
            assert (await reader.readline()).startswith(b"HTTP/1.1 " + status)
            writer.close()
    finally:
        server.close()


async def test_each_harness_proxy_reaches_its_own_hosts_and_no_other(monkeypatch: pytest.MonkeyPatch) -> None:
    scopes: dict[str, tuple[str, ...]] = {}

    class FakeSidecar:
        network = "px-run"

        def __init__(self, _world: str, _meter: str, hosts: tuple[str, ...], egress_scopes: dict) -> None:
            assert "api.a.example" not in hosts  # no harness's own host is open to every box
            scopes.update(egress_scopes)

        async def up(self, _run_id: str) -> SimpleNamespace:
            return SimpleNamespace(
                world_host="http://127.0.0.1:1/mcp", world_internal="http://sidecar:7801/mcp",
                meter_host="http://127.0.0.1:2", meter_internal="http://sidecar:7802",
                egress_internal="http://sidecar:7803",
            )  # fmt: skip

    monkeypatch.setattr(services_module, "Sidecar", FakeSidecar)
    svc = Services(
        isolation=Isolation.DOCKER, public_url=None, need_meter=False, run_id="t",
        egress_hosts=("openrouter.ai",),
        harness_egress={"a": ("api.a.example",), "b": ("api.b.example",), "c": ()},
    )  # fmt: skip
    await svc.start()
    proxy_a, proxy_b = urlsplit(svc.egress_proxy("a")), urlsplit(svc.egress_proxy("b"))
    assert (proxy_a.hostname, proxy_a.port, proxy_a.username) == ("sidecar", 7803, egress.PROXY_USER)
    assert proxy_a.password is not None and proxy_b.password is not None and proxy_a.password != proxy_b.password
    # Only a harness that declares hosts gets a credential, and it opens that harness's hosts alone.
    assert scopes == {proxy_a.password: ("api.a.example",), proxy_b.password: ("api.b.example",)}
    assert svc.egress_proxy("c") == "http://sidecar:7803"  # declares none: the model endpoints only
    allowlist = egress.Allowlist(svc.egress_hosts, scopes)
    for own, other, credential in (("api.a.example", "api.b.example", proxy_a.password),
                                   ("api.b.example", "api.a.example", proxy_b.password)):  # fmt: skip
        assert egress.allowed(own, 443, allowlist.for_credential(credential))
        assert not egress.allowed(other, 443, allowlist.for_credential(credential))
