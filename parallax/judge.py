"""Typed LLM fallback transport. All semantic grading is routed through parallax.semantic."""

from __future__ import annotations

import os
from collections.abc import Sequence
from urllib.parse import urlsplit

from pydantic import Field, PrivateAttr

from parallax.models import JsonObject, JsonValue, Model


class MissingEvidence(Exception):
    """A semantic judgement cannot be made from available evidence."""


_GATEWAYS = frozenset({"openrouter", "inference_net", "vercel"})  # routing prefixes, not vendors
# Bare model names (no "vendor/" prefix) resolved to their vendor family.
_BARE_FAMILIES = (
    ("claude", "anthropic"),
    ("gpt", "openai"),
    ("o1", "openai"),
    ("o3", "openai"),
    ("o4", "openai"),
    ("codex", "openai"),
    ("gemini", "google"),
    ("gemma", "google"),
    ("grok", "x-ai"),
    ("llama", "meta-llama"),
    ("qwen", "qwen"),
    ("deepseek", "deepseek"),
    ("mistral", "mistralai"),
    ("glm", "z-ai"),
    ("kimi", "moonshotai"),
)


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_KEY_ENV = "OPENROUTER_API_KEY"
VERCEL_GATEWAY_HOST = "ai-gateway.vercel.sh"
OPENROUTER_HOST = "openrouter.ai"
PROVIDERS_ENV = "PARALLAX_JUDGE_PROVIDERS"
"""Comma-separated upstream providers the fallback may be served by, in preference order. A gateway spreads one
model over many hosts, and not all of them enforce `response_format`: on 2026-11-16 four of the AI Gateway's ten
DeepSeek V4.1 Flash 1017 hosts (boundless, digitalocean, gmicloud, morph) ignored the strict schema on 23 of 23
calls and invented their own keys, while the other six matched it on every call."""
IGNORED_OPENROUTER_HOSTS = ("OpenInference",)
"""OpenRouter hosts the judge is never served by unless `PROVIDERS_ENV` names them. On 2026-11-17 OpenInference served
the semantic quality call of a 70k-token saas-invoice-chase-reconcile trial with DeepSeek V4.1 Flash 1017 and failed
30 of 30 times: it answered that state it had been sent was absent, abstaining on up to ten checks, or stopped at
`finish_reason: length`. Seven other hosts (Wafer, Ambient, Relace, Sail Research, DeepInfra, Fireworks, Together)
judged the same input 42 of 42 times without one abstention (agent-labs-dev/parallax#65)."""
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1017"
"""The fallback panel when none is named: the newest DeepSeek V4.1 Flash release, pinned by its dated id so a
comparison's judge cannot move under it, on OpenRouter."""


class JudgePanel(Model):
    models: tuple[str, ...] = Field(min_length=1)  # from --judge, PARALLAX_JUDGE_MODELS or DEFAULT_MODEL


class JudgeConfig(Model):
    base_url: str
    api_key: str
    providers: tuple[str, ...] = ()  # `PROVIDERS_ENV`; empty lets the gateway route

    _daily_cap_reason: str | None = PrivateAttr(default=None)

    @property
    def daily_cap_reason(self) -> str | None:
        return self._daily_cap_reason

    def record_daily_cap(self, status: int, message: str | None) -> bool:
        # This is OpenRouter's gateway-level credential cap. Other 403s and 429 rate limits
        # do not prove that this credential is exhausted for the run.
        if (
            urlsplit(self.base_url).hostname == OPENROUTER_HOST
            and status == 403
            and message == "Key limit exceeded (daily limit)"
        ):
            self._daily_cap_reason = f"HTTP {status}: {message}"
            return True
        return False

    def routing(self, avoid: Sequence[str] = ()) -> JsonObject:
        """The request fields that route the judge, in the gateway's own shape. OpenRouter is always told to use only
        hosts that support every parameter sent, the strict `response_format` among them: by default a host that
        ignores it can still serve the request (openrouter.ai/docs/guides/routing/provider-selection). The AI Gateway
        has no such filter, so there only `providers` holds the judge to hosts that enforce the schema. Unpinned, OpenRouter
        also skips `IGNORED_OPENROUTER_HOSTS`. `avoid` names the hosts whose reply of this request was cut off
        by the token limit: they are dropped from the pinned hosts while another remains, and ignored when unpinned."""
        host = urlsplit(self.base_url).hostname
        avoided = {name.casefold() for name in avoid}  # a reply names its host for display: "DeepInfra" for `deepinfra`
        hosts: list[JsonValue] = [p for p in self.providers if p.casefold() not in avoided] or [*self.providers]
        pinned: JsonObject = {"only": hosts, "order": hosts} if self.providers else {}
        if host == OPENROUTER_HOST:
            provider: JsonObject = {"require_parameters": True, **pinned}
            if pinned:
                provider["allow_fallbacks"] = False
            else:
                provider["ignore"] = [*IGNORED_OPENROUTER_HOSTS, *avoid]
            return {"provider": provider}
        if not self.providers:
            return {}
        if host == VERCEL_GATEWAY_HOST:
            return {"providerOptions": {"gateway": pinned}}
        raise JudgeConfigError(f"${PROVIDERS_ENV} is set, but {self.base_url} is not a gateway it can route")


class JudgeConfigError(Exception):
    """The judge endpoint is not configured although a panel is."""


class JudgeItem(Model):
    q: str
    # `why` before `yes`: a strict schema is decoded in field order, so the reason is written before the verdict. With
    # `yes` first, DeepSeek V4.1 Flash sometimes committed to null and then wrote that the evidence was sufficient.
    why: str  # required so the strict response schema below is valid on OpenAI as well
    yes: bool | None


class JudgeReply(Model):
    items: tuple[JudgeItem, ...]


def judge_key() -> str | None:
    """The judge's key: its own, else the OpenRouter key."""
    return os.environ.get("PARALLAX_JUDGE_API_KEY") or os.environ.get(OPENROUTER_KEY_ENV) or None


def panel_from_env() -> JudgePanel | None:
    """`PARALLAX_JUDGE_MODELS`, else `DEFAULT_MODEL` once a key can reach it, else no panel."""
    raw = os.environ.get("PARALLAX_JUDGE_MODELS", "")
    models = tuple(m.strip() for m in raw.split(",") if m.strip())
    if models:
        return JudgePanel(models=models)
    return JudgePanel(models=(DEFAULT_MODEL,)) if judge_key() is not None else None


def providers_from_env() -> tuple[str, ...]:
    return tuple(p.strip() for p in os.environ.get(PROVIDERS_ENV, "").split(",") if p.strip())


def config_from_env() -> JudgeConfig:
    api_key = judge_key()
    if api_key is None:
        raise JudgeConfigError(f"a judge panel needs PARALLAX_JUDGE_API_KEY or ${OPENROUTER_KEY_ENV}")
    providers = providers_from_env()
    config = JudgeConfig(
        base_url=os.environ.get("PARALLAX_JUDGE_BASE_URL") or OPENROUTER_BASE_URL, api_key=api_key, providers=providers
    )
    config.routing()  # an unroutable provider list fails here, at configuration, not on every judged trial
    return config


def family(model: str) -> str:
    """Vendor family: the first non-gateway path segment, or inferred from a bare model name."""
    provider, separator, routed = model.lower().partition(":")
    if separator and provider not in _GATEWAYS:
        return provider
    normalized = routed if separator else model.lower()
    parts = [p for p in normalized.split("/") if p]
    while len(parts) > 1 and parts[0] in _GATEWAYS:
        parts = parts[1:]
    if len(parts) > 1:
        return parts[0]
    name = parts[0] if parts else model.lower()
    return next((fam for prefix, fam in _BARE_FAMILIES if name.startswith(prefix)), name)
