"""Agent products under test. One is built in; the rest are installed packages that name theirs as an entry point."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path

from parallax.scenario import Harness

GROUP = "parallax.harnesses"


@dataclass(frozen=True)
class Product:
    """What a `parallax.harnesses` entry point names. A product with no `compose` file needs no sandbox of its own."""

    open: Harness
    compose: Path | None = None


def load(name: str) -> Product:
    if name == "hermes":
        from parallax.agents.hermes import COMPOSE, hermes

        return Product(hermes, COMPOSE)
    found = [ep for ep in entry_points(group=GROUP) if ep.name == name]
    if len(found) != 1:
        raise ValueError(f"{len(found)} installed packages provide a harness named {name!r}")
    product = found[0].load()
    if not isinstance(product, Product):
        raise ValueError(f"{found[0].value} is not a parallax.agents.Product")
    return product
