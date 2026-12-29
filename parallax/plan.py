"""What a campaign settles before it spends anything: the tasks every side can attempt, and what each model can cost."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence

import httpx
from inspect_ai.model import GenerateConfig, Model, ModelCost, ModelInfo, get_model, get_model_info, set_model_info
from pydantic import BaseModel, ConfigDict, JsonValue

from parallax.agents import Product
from parallax.judge import OPENROUTER_BASE_URL, JudgeConfig, providers_from_env
from parallax.models import Capability, Task

OPENROUTER = "openrouter/"
HIDDEN_RETRIES = 0  # the HTTP client's own, which the budget never sees. Inspect retries instead, and each try is held


def eligible(tasks: Sequence[Task], products: Mapping[str, Product]) -> tuple[list[Task], dict[str, str]]:
    """The tasks every product can attempt, and why each other one is left out for all of them.

    Leaving a task out for one side alone would turn what a product does not offer into a difference in quality.
    """
    kept, left_out = [], {}
    for task in tasks:
        needs = set(task.meta.requires)
        if Capability.WORLD_CLOCK in needs:
            left_out[task.id] = "its dates are fixed, and agents run on the real clock"
            continue
        missing = {name: sorted(c.value for c in needs - p.can) for name, p in products.items() if needs - p.can}
        if missing:
            left_out[task.id] = "; ".join(f"{name} has no {', '.join(caps)}" for name, caps in missing.items())
        else:
            kept.append(task)
    return kept, left_out


def agent(name: str, config: GenerateConfig) -> Model:
    """The model a harness runs on. A harness writes its own tools, and Inspect would mark each one strict.

    A host then refuses every request with an optional argument in a tool, so the harness never gets a reply.
    """
    return (
        get_model(name, config=config, strict_tools=False, max_retries=HIDDEN_RETRIES)
        if name.startswith(OPENROUTER)
        else get_model(name, config=config)
    )


def judges(models: Iterable[str]) -> list[Model]:
    """The panel on OpenRouter, held to hosts that enforce the reply's schema."""
    config = JudgeConfig(base_url=OPENROUTER_BASE_URL, api_key="", providers=providers_from_env())
    provider = config.routing()["provider"]
    return [get_model(OPENROUTER + name, provider=provider, max_retries=HIDDEN_RETRIES) for name in models]


def price(model: str, client: httpx.Client) -> None:
    """Tell the budget what `model` can cost: the highest price any OpenRouter host of it asks."""
    known = get_model_info(model)
    if known is not None and known.cost is not None:
        return
    if not model.startswith(OPENROUTER):
        raise ValueError(f"{model} has no known price, so a budget cannot hold it; name an {OPENROUTER} model")
    reply = client.get(f"{OPENROUTER_BASE_URL}/models/{model.removeprefix(OPENROUTER)}/endpoints")
    reply.raise_for_status()
    hosts = [Host.model_validate(h) for h in reply.json()["data"]["endpoints"]]
    set_model_info(model, dearest(model, hosts))


class Rates(BaseModel):
    """Dollars per token, as OpenRouter writes them. An override replaces them at some hours or prompt lengths."""

    model_config = ConfigDict(extra="ignore")

    prompt: float
    completion: float
    input_cache_read: float | None = None
    input_cache_write: float | None = None
    request: float = 0
    overrides: tuple[dict[str, JsonValue], ...] = ()

    def every(self) -> list[Rates]:
        base = self.model_dump(exclude={"overrides"})
        return [self, *(Rates.model_validate({**base, **changed}) for changed in self.overrides)]


class Host(BaseModel):
    model_config = ConfigDict(extra="ignore")

    pricing: Rates
    context_length: int | None = None


def dearest(model: str, hosts: Sequence[Host]) -> ModelInfo:
    rates = [r for host in hosts for r in host.pricing.every()]
    if not rates:
        raise ValueError(f"no OpenRouter host serves {model}")
    if any(r.request for r in rates):
        raise ValueError(f"{model} also charges per request, which the budget does not count")

    def most(of: Callable[[Rates], float | None]) -> float:
        return 1e6 * max(r.prompt if (rate := of(r)) is None else rate for r in rates)

    lengths = [h.context_length for h in hosts]
    return ModelInfo(
        context_length=None if None in lengths else max(n for n in lengths if n is not None),
        cost=ModelCost(
            input=most(lambda r: r.prompt),
            output=most(lambda r: r.completion),
            input_cache_read=most(lambda r: r.input_cache_read),
            input_cache_write=most(lambda r: r.input_cache_write),
        ),
    )
