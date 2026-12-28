"""Structural seams between slices.

Attribute members are declared as read-only properties so an implementation may
satisfy them with either a plain attribute or a property.

MCP SDK notes (mcp 2.0.0, verified against the installed package in wave 0):
- server: `mcp.server.lowlevel.Server(name, on_list_tools=..., on_call_tool=...)`; handlers are
  constructor callbacks taking `(ctx, params)`, not decorators as in 1.x.
- streamable HTTP: `Server.streamable_http_app(streamable_http_path="/mcp", host=...) -> Starlette`
  (or `mcp.server.streamable_http_manager.StreamableHTTPSessionManager` to mount it yourself).
  With `host` in 127.0.0.1/localhost it auto-enables DNS-rebinding protection, which rejects
  any other Host header (e.g. `sidecar:7801`): pass `transport_security` explicitly for docker.
- stdio: `mcp.server.stdio.stdio_server()`; client stdio: `mcp.client.stdio.stdio_client`.
- client: `mcp.client.streamable_http.streamable_http_client(url, http_client=...)` yields the
  transport streams for `mcp.ClientSession`; it takes an `httpx2.AsyncClient` (the `httpx2`
  package, not `httpx`), so auth headers go on that client. `mcp.Client` is the high-level wrapper.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from parallax.models import HarnessInfo, JsonObject, Persona, Task, Timing, Trial, TurnInput, TurnOutput

if TYPE_CHECKING:
    from parallax.harnesses.base import OutputTail


class Proc(Protocol):
    # Monotonic time the process exited (or was killed); None until `communicate` returns. Output a
    # descendant keeps writing after it is not the process's time.
    exited_at: float | None

    async def communicate(
        self, stdin: bytes | None, timeout_s: float | None, *, quiet_s: float | None = None
    ) -> tuple[int | None, str, str]: ...

    async def kill(self) -> None: ...


class BoxHandle(Protocol):
    """Provided by box.py."""

    @property
    def workspace(self) -> Path: ...

    @property
    def home(self) -> Path: ...

    async def spawn(self, argv: Sequence[str], *, env: Mapping[str, str], cwd: Path) -> Proc: ...

    async def write_file(self, path: Path, data: bytes) -> None: ...


class Harness(Protocol):
    @property
    def info(self) -> HarnessInfo: ...

    async def start(self, trial: Trial, box: BoxHandle) -> None: ...

    async def turn(self, t: TurnInput) -> TurnOutput: ...

    async def stop(self) -> None:
        """Idempotent; never deletes evidence."""
        ...

    async def version(self, box: BoxHandle) -> str: ...


# Optional harness hooks, read by the runner after `stop` and written into the trial's row. A harness
# implements any of them; one that does not leaves the row's field at its default, absent from the row.


@runtime_checkable
class TrialTiming(Protocol):
    """What the trial's agent time measures, and its phases (`TrialResult.timing_basis`, `timing_breakdown`)."""

    def trial_timing(self) -> Timing | None: ...


@runtime_checkable
class TrialCosts(Protocol):
    """Spend by component in USD (`TrialResult.cost_by_component`), every component of the trial's cost: the row's
    `cost_usd` is their sum. A component whose price is unknown is None; the row then omits it, and its `cost_usd` is
    unknown too."""

    def trial_costs(self) -> Mapping[str, float | None]: ...


@runtime_checkable
class TrialDetails(Protocol):
    """Secret-free facts the row carries for its plugin (`TrialResult.details`), such as a pooled lease's wait."""

    def trial_details(self) -> JsonObject: ...


@runtime_checkable
class TrialSecrets(Protocol):
    """Credentials the harness came to hold during the trial, such as a browser's CDP endpoint: the runner scrubs them,
    with the trial's own, from everything it writes."""

    def trial_secrets(self) -> Sequence[str]: ...


@runtime_checkable
class TrialTraceLinks(Protocol):
    """Traces of the agent's own turns (URLs or trace ids), linked from the trial's trace (`TrialResult.trace_links`)."""

    def trial_trace_links(self) -> Sequence[str]: ...


class WorldState(Protocol):
    """What a Service sees of the world; implemented by world.core.World."""

    @property
    def now(self) -> datetime: ...

    @property
    def persona(self) -> Persona: ...

    def table(self, name: str) -> dict[str, JsonObject]:
        """Mutable id -> row view of table `name` ("svc.table"); changes surface in the diff."""
        ...

    def new_id(self, prefix: str) -> str:
        """Deterministic: prefix + per-world counter."""
        ...


@runtime_checkable
class TaskBound(Protocol):
    """A harness that needs task declarations before setup (oracle replay or real accounts)."""

    def bind_task(self, task: Task) -> None: ...


@runtime_checkable
class AccountBound(Protocol):
    """A harness whose agent acts as an account the task cannot choose, such as a product login minted
    per trial. `account` runs after `bind_task` and before the world is seeded, and returns that account's
    email (None: the persona's own). The task is then rebound to it (`rebind_persona`) and bound again, so
    the world and its grading know the user by the one address the agent sees."""

    async def account(self, trial_id: str) -> str | None: ...


@runtime_checkable
class Configured(Protocol):
    @property
    def config_hash(self) -> str: ...


@runtime_checkable
class RawLogged(Protocol):
    """A harness that keeps its raw process output (bounded) for the trial's harness.log."""

    output_tail: OutputTail


@runtime_checkable
class StderrTailed(Protocol):
    stderr_tail: str


@runtime_checkable
class Caveated(Protocol):
    """A harness that learns, as late as its own cleanup, what the trial's row must carry: reasons the
    verdict is INVALID, and notes beside it. Read after `stop`."""

    trial_invalid: list[str]
    trial_notes: list[str]


@runtime_checkable
class TrialMetadata(Protocol):
    """Secret-free structured setup facts that semantic evidence may need to interpret."""

    trial_metadata: JsonObject


@runtime_checkable
class TrialMetrics(Protocol):
    """Named measurements a harness reports for the trial row (`TrialResult.metrics`). Read after `stop`."""

    trial_metrics: dict[str, float]


@runtime_checkable
class TurnTimed(Protocol):
    """A harness that can say how much of a turn that raised was the agent's own time: its wait on
    the agent, not the bookkeeping it does after (reading usage back, say). None when it cannot say."""

    def agent_elapsed_ms(self) -> int | None: ...
