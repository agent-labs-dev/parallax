"""Agent products under test. Hermes and the controls are built in; an installed package names its own as an entry
point."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path

from parallax.models import Capability
from parallax.scenario import Harness

GROUP = "parallax.harnesses"
WORLD_ONLY = frozenset({Capability.MCP, Capability.MULTI_TURN})
WITH_FILES = WORLD_ONLY | {Capability.WORKSPACE, Capability.SHELL}


@dataclass(frozen=True)
class Product:
    """What a `parallax.harnesses` entry point names."""

    open: Harness
    compose: Path | None = None  # a product with none needs no sandbox of its own
    can: frozenset[Capability] = WORLD_ONLY  # what a task may require of it
    needs_model: bool = False  # requires an explicit override when it has no default
    default_model: str | None = None  # for a product whose model calls go through Inspect
    version: int = 0  # Inspect task version, bumped for incompatible harness changes


def builtin(name: str) -> Product | None:
    from parallax.agents import controls, hermes

    match name:
        case "hermes":
            return Product(
                hermes.hermes,
                hermes.COMPOSE,
                WITH_FILES | {Capability.MEMORY},
                default_model=hermes.DEFAULT_MODEL,
                version=1,
            )
        case "oracle":
            return Product(controls.oracle, controls.COMPOSE, WITH_FILES | {Capability.MEMORY})
        case "null-claim":
            return Product(controls.null(name, controls.CLAIM), controls.COMPOSE, WITH_FILES | {Capability.MEMORY})
        case "null-refuse":
            return Product(controls.null(name, controls.REFUSE), controls.COMPOSE, WITH_FILES | {Capability.MEMORY})
        case _:
            return None


def load(name: str) -> Product:
    if (product := builtin(name)) is not None:
        return product
    found = [ep for ep in entry_points(group=GROUP) if ep.name == name]
    if len(found) != 1:
        raise ValueError(f"{len(found)} installed packages provide a harness named {name!r}")
    product = found[0].load()
    if not isinstance(product, Product):
        raise ValueError(f"{found[0].value} is not a parallax.agents.Product")
    return product
