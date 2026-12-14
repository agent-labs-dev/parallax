"""The sidecar's egress proxy: HTTPS to the model endpoints a harness calls itself, and nothing else.

A docker box sits on an internal network whose only way out is the sidecar. A harness that talks to its model
provider directly (not through the meter) gets `HTTPS_PROXY` pointing here. A CONNECT to an allowed host on port 443
is tunnelled; every other request is refused, so the box keeps no general internet access.

Every client reaches the model endpoints. A harness that declares `egress_hosts` gets a proxy credential of its own
(`http://px:<credential>@sidecar:7803`), and only a CONNECT carrying that credential also reaches those hosts, so one
harness's box never reaches another harness's product API.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import functools
import json
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field

# Model endpoints only: a host listed here, or any subdomain of it.
ALLOWED_HOSTS = ("openrouter.ai",)
ALLOWED_PORT = 443
HEADER_LIMIT = 16 * 1024
CONNECT_TIMEOUT_S = 15.0
# What a proxied container reaches directly: the run's own sidecar (the meter is plain HTTP on it, which
# this proxy refuses) and loopback.
NO_PROXY = "sidecar,localhost,127.0.0.1"
HOSTS_ENV = "PARALLAX_EGRESS_HOSTS"  # comma-separated: the hosts every client reaches
SCOPES_ENV = "PARALLAX_EGRESS_SCOPES"  # JSON {credential: [host, ...]}: the hosts one harness's credential adds
PROXY_USER = "px"
CHALLENGE = (
    b"HTTP/1.1 407 Proxy Authentication Required\r\n"
    b'Proxy-Authenticate: Basic realm="parallax"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n'
)


def proxy_env(proxy: str) -> dict[str, str]:
    """The environment that sends a container's HTTP clients through the sidecar's proxy at `proxy`, and keeps the
    sidecar itself direct."""
    return {
        **dict.fromkeys(("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"), proxy),
        **dict.fromkeys(("NO_PROXY", "no_proxy"), NO_PROXY),
    }


def scoped_proxy(proxy: str, credential: str) -> str:
    """`proxy` with a harness's credential as its userinfo; HTTP clients send it as `Proxy-Authorization`."""
    scheme, _, rest = proxy.partition("://")
    return f"{scheme}://{PROXY_USER}:{credential}@{rest}"


@dataclass(frozen=True)
class Allowlist:
    hosts: tuple[str, ...] = ALLOWED_HOSTS  # what every client reaches: the model endpoints
    scopes: Mapping[str, tuple[str, ...]] = field(default_factory=dict)  # credential: one harness's own hosts

    def for_credential(self, credential: str | None) -> tuple[str, ...]:
        return (*self.hosts, *self.scopes.get(credential, ())) if credential is not None else self.hosts


MODEL_ONLY = Allowlist()


def proxy_credential(head: bytes) -> str | None:
    """The password of a CONNECT's `Proxy-Authorization: Basic` header, or None without a readable one."""
    for line in head.decode("latin-1").split("\r\n")[1:]:
        name, _, value = line.partition(":")
        scheme, _, token = value.strip().partition(" ")
        if name.strip().lower() == "proxy-authorization" and scheme.lower() == "basic":
            try:
                return base64.b64decode(token.strip(), validate=True).decode().partition(":")[2]
            except (binascii.Error, UnicodeDecodeError):
                return None
    return None


def allowed(host: str, port: int, allowed_hosts: tuple[str, ...] = ALLOWED_HOSTS) -> bool:
    host = host.lower().rstrip(".")
    return port == ALLOWED_PORT and any(host == h or host.endswith("." + h) for h in allowed_hosts)


async def pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while chunk := await reader.read(65536):
            writer.write(chunk)
            await writer.drain()
    except (ConnectionError, asyncio.IncompleteReadError):
        pass
    finally:
        with contextlib.suppress(Exception):
            writer.close()


async def handle(
    client_r: asyncio.StreamReader, client_w: asyncio.StreamWriter, allowlist: Allowlist = MODEL_ONLY
) -> None:
    try:
        head = await asyncio.wait_for(client_r.readuntil(b"\r\n\r\n"), CONNECT_TIMEOUT_S)
        method, target, *_ = head.split(b"\r\n", 1)[0].decode("latin-1").split(" ")
        host, _, port_text = target.rpartition(":")
        credential = proxy_credential(head)
        if (
            method != "CONNECT"
            or not port_text.isdigit()
            or not allowed(host, int(port_text), allowlist.for_credential(credential))
        ):
            scoped = method == "CONNECT" and port_text.isdigit() and credential is None
            if scoped and any(allowed(host, int(port_text), hosts) for hosts in allowlist.scopes.values()):
                # Some clients (git among them) send their credential only once challenged for it.
                client_w.write(CHALLENGE)
            else:
                client_w.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
            await client_w.drain()
            client_w.close()
            return
        upstream_r, upstream_w = await asyncio.wait_for(
            asyncio.open_connection(host, int(port_text)), CONNECT_TIMEOUT_S
        )
    except (OSError, ValueError, TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
        with contextlib.suppress(Exception):
            client_w.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
            await client_w.drain()
        client_w.close()
        return
    client_w.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
    await client_w.drain()
    await asyncio.gather(pipe(client_r, upstream_w), pipe(upstream_r, client_w))


async def serve(host: str, port: int, allowlist: Allowlist) -> None:
    handler = functools.partial(handle, allowlist=allowlist)
    server = await asyncio.start_server(handler, host, port, limit=HEADER_LIMIT)
    async with server:
        await server.serve_forever()


def main() -> None:
    host, _, port = sys.argv[1].rpartition(":")
    configured = tuple(host for host in os.environ.get(HOSTS_ENV, "").split(",") if host) or ALLOWED_HOSTS
    scopes = {credential: tuple(hosts) for credential, hosts in json.loads(os.environ.get(SCOPES_ENV) or "{}").items()}
    asyncio.run(serve(host, int(port), Allowlist(configured, scopes)))


if __name__ == "__main__":
    main()
