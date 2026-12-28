"""A run whose services only partly start leaves nothing listening."""

import asyncio
import contextlib
import socket
from collections.abc import AsyncGenerator

import pytest
from parallax import services as services_module
from parallax.models import Isolation
from parallax.services import serve_embedded, services
from starlette.applications import Starlette


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def listening(port: int) -> bool:
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
async def test_a_failed_or_cancelled_public_check_stops_the_world_server(
    monkeypatch: pytest.MonkeyPatch, failure: type[BaseException]
) -> None:
    async def fail(*_args: object, **_kwargs: object) -> None:
        raise failure

    monkeypatch.setattr(services_module, "check_public_world", fail)
    port = free_port()
    with pytest.raises(failure):
        async with services(Isolation.REMOTE, "https://world.test", False, "partial", world_port=port):
            pass
    assert not listening(port)


async def test_a_cancel_during_server_startup_stops_the_server() -> None:
    entered = asyncio.Event()
    exited = asyncio.Event()

    @contextlib.asynccontextmanager
    async def slow_lifespan(_app: Starlette) -> AsyncGenerator[None]:
        entered.set()
        await asyncio.sleep(0.2)
        try:
            yield
        finally:
            exited.set()

    port = free_port()
    starting = asyncio.create_task(serve_embedded(Starlette(lifespan=slow_lifespan), "127.0.0.1", port))
    await entered.wait()
    starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting
    assert exited.is_set()
    assert not listening(port)


async def test_one_failed_stop_does_not_skip_the_rest_of_the_teardown() -> None:
    stopped: list[str] = []

    class Server:
        def __init__(self, name: str, error: Exception | None = None) -> None:
            self.name, self.error = name, error

        async def stop(self) -> None:
            stopped.append(self.name)
            if self.error is not None:
                raise self.error

        down = stop

    svc = services_module.Services(Isolation.HOST, None, False, "teardown")
    svc._embedded = [Server("world"), Server("meter", RuntimeError("meter stop failed"))]  # ty: ignore[invalid-assignment]
    svc._sidecar = Server("sidecar")  # ty: ignore[invalid-assignment]
    with pytest.raises(RuntimeError, match="meter stop failed"):
        await svc.stop()
    assert stopped == ["meter", "world", "sidecar"]
