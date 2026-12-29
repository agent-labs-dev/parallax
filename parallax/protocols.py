"""Structural seams between slices."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from parallax.models import JsonObject, Persona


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
