"""Seeded worlds over MCP's streamable HTTP, one process serving every trial.

Each registered world gets a fresh bearer token, and a request reaches only the world its token names. The MCP layer is
a thin relay: tool names, schemas and results are exactly the world's, and every call lands in the world's own log.
"""

from __future__ import annotations

import contextlib
import json
import secrets
from collections.abc import AsyncGenerator, Mapping

import mcp.types as types
from mcp.server.context import ServerRequestContext
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from pydantic import JsonValue
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from starlette.types import Receive, Scope, Send

from parallax.world.core import World
from parallax.world.service import ToolSpec

MCP_PATH = "/mcp"  # the whole world; `/mcp/<service>` serves one service's tools, as one app
IDENTITY_PATH = "/_identity"
SERVER_NAME = "parallax-world"


def _mcp_tool(spec: ToolSpec) -> types.Tool:
    annotations = types.ToolAnnotations(
        read_only_hint=not spec.mutates, destructive_hint=spec.mutates and not spec.additive
    )
    return types.Tool(name=spec.name, description=spec.description, input_schema=spec.input_schema,
                      annotations=annotations)  # fmt: skip


def _tool_result(ok: bool, result: JsonValue) -> types.CallToolResult:
    # Text content for every client; structured content too when the result is an object,
    # which is what lets WorldClient recover the exact JSON value.
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(result, ensure_ascii=False))],
        structured_content=result if isinstance(result, dict) else None,
        is_error=not ok,
    )


def _bearer(headers: Mapping[str, str]) -> str:
    scheme, _, token = headers.get("authorization", "").partition(" ")
    return token.strip() if scheme.lower() == "bearer" else ""


def _service(path: str) -> str | None:
    """The service of a per-app MCP path (`/mcp/mail` -> mail); None for the whole world at `/mcp`."""
    return path.rstrip("/").removeprefix(MCP_PATH).removeprefix("/") or None


class WorldServer:
    def __init__(self) -> None:
        self._worlds: dict[str, World] = {}  # by bearer token
        self._identity = secrets.token_urlsafe(32)
        self._mcp = Server(SERVER_NAME, on_list_tools=self._list_tools, on_call_tool=self._call_tool)

    def register(self, world: World) -> str:
        token = secrets.token_urlsafe(32)
        self._worlds[token] = world
        return token

    def unregister(self, token: str) -> None:
        del self._worlds[token]

    def app(self) -> Starlette:
        # No DNS-rebinding protection: a product reaches this server under a tunnel's or a container's hostname, and
        # every request is already authorised by a per-trial token.
        manager = StreamableHTTPSessionManager(app=self._mcp, json_response=True)

        @contextlib.asynccontextmanager
        async def lifespan(_: Starlette) -> AsyncGenerator[None]:
            async with manager.run():
                yield

        routes = [
            Route(IDENTITY_PATH, self._identify, methods=["GET"]),
            Route(MCP_PATH, endpoint=_McpEndpoint(self._worlds, manager)),
            Route(MCP_PATH + "/{service}", endpoint=_McpEndpoint(self._worlds, manager)),
        ]
        return Starlette(routes=routes, lifespan=lifespan)

    async def _identify(self, request: Request) -> Response:
        """Tells a registered trial which server it reached, so a tunnel that leads elsewhere is caught."""
        if _bearer(request.headers) not in self._worlds:
            return JSONResponse({"error": "unknown or missing bearer token"}, status_code=401)
        return JSONResponse({"server": self._identity})

    def _target(self, ctx: ServerRequestContext) -> tuple[World, str | None]:
        request = ctx.request
        world = self._worlds.get(_bearer(request.headers)) if isinstance(request, Request) else None
        if world is None or not isinstance(request, Request):
            # The HTTP layer already rejected unknown tokens; reaching here means a world
            # was unregistered mid-session, which must not fall through to another world.
            raise PermissionError("world unregistered")
        return world, _service(request.url.path)

    async def _list_tools(
        self, ctx: ServerRequestContext, params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        world, service = self._target(ctx)
        return types.ListToolsResult(tools=[_mcp_tool(s) for s in world.specs() if _serves(service, s.name)])

    async def _call_tool(self, ctx: ServerRequestContext, params: types.CallToolRequestParams) -> types.CallToolResult:
        world, service = self._target(ctx)
        if not _serves(service, params.name):
            # Another app's tool is not on this server, as with a real one; the world never sees the call.
            return _tool_result(False, {"error": "not_found", "message": f"unknown tool {params.name}"})
        return _tool_result(*await world.call(params.name, dict(params.arguments or {})))


def _serves(service: str | None, tool: str) -> bool:
    return service is None or tool.startswith(f"{service}_")


class _McpEndpoint:
    # A class instance (not a function) so Starlette's Route treats it as a raw ASGI app,
    # which the streamable-HTTP transport needs for its streaming responses.
    def __init__(self, worlds: Mapping[str, World], manager: StreamableHTTPSessionManager) -> None:
        self._worlds = worlds
        self._manager = manager

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        request = Request(scope)
        world = self._worlds.get(_bearer(request.headers))
        if world is None:
            await JSONResponse({"error": "unknown or missing bearer token"}, status_code=401)(scope, receive, send)
            return
        service = _service(request.url.path)
        if service is not None and service not in world.services():
            await JSONResponse({"error": f"no app {service!r} in this world"}, status_code=404)(scope, receive, send)
            return
        await self._manager.handle_request(scope, receive, send)
