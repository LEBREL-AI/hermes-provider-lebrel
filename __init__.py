"""Lebrel model provider for Hermes Agent.

Registers ``lebrel`` (alias ``lebrel-ai``) over Lebrel's attested,
OpenAI-compatible Chat Completions endpoint, ``https://attested.lebrel.ai/v1``:
Lebrel's own uncensored editions and the open models its router relays
(DeepSeek, Qwen, Kimi, GLM).

The ``/model`` picker reads the live public catalog
(``GET https://attested.lebrel.ai/v1/models``) without sending the API key,
and falls back to the models below when the catalog cannot be reached.
"""

from __future__ import annotations

import json
import logging
import urllib.request
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

logger = logging.getLogger(__name__)

VERSION = "1.0.0"
API_KEY_ENV = "LEBREL_API_KEY"
BASE_URL_ENV = "LEBREL_BASE_URL"
BASE_URL = "https://attested.lebrel.ai/v1"
USER_AGENT = f"hermes-provider-lebrel/{VERSION}"

# What one step asks a model to write when the user sets no max_tokens. Lebrel
# holds the cost of the longest answer a request allows against the balance
# while it runs, so the models' full output limits (131,072 to 393,216 tokens)
# would hold dollars for answers that run to a few thousand tokens. 32,768 is
# DeepSeek's own default for V4.1 Flash and what Lebrel's Hermes guide sets.
STEP_OUTPUT_TOKENS = 32_768

# The public catalog on 22 December 2026, Lebrel's own edition first. Shown
# only when the live catalog cannot be reached.
FALLBACK_MODELS: tuple[str, ...] = (
    "lebrel/deepseek-v4.1-flash-uncensored",
    "deepseek/deepseek-v4-pro",
    "deepseek/deepseek-v4.1-flash",
    "moonshotai/kimi-k3",
    "moonshotai/kimi-k3.1-pro",
    "qwen/qwen3.8-flash",
    "qwen/qwen3.8-max",
    "qwen/qwen4-max",
    "z-ai/glm-5.3",
    "z-ai/glm-5.3-flash",
    "z-ai/glm-5.4",
)


def _capabilities(context_window: int, vision: bool) -> dict[str, Any]:
    return {
        "supports_reasoning": True,
        "supports_vision": vision,
        "supports_tools": True,
        "context_window": context_window,
    }


# Context windows are the ones Lebrel serves; vision follows each model's
# input_modalities in the public catalog.
MODEL_CAPABILITIES: dict[str, dict[str, Any]] = {
    "lebrel/deepseek-v4.1-flash-uncensored": _capabilities(1_048_544, vision=True),
    "deepseek/deepseek-v4-pro": _capabilities(1_048_576, vision=False),
    "deepseek/deepseek-v4.1-flash": _capabilities(1_048_576, vision=True),
    "moonshotai/kimi-k3": _capabilities(1_048_576, vision=True),
    "moonshotai/kimi-k3.1-pro": _capabilities(1_048_576, vision=True),
    "qwen/qwen3.8-flash": _capabilities(1_000_000, vision=True),
    "qwen/qwen3.8-max": _capabilities(1_000_000, vision=True),
    "qwen/qwen4-max": _capabilities(1_000_000, vision=True),
    "z-ai/glm-5.3": _capabilities(1_048_576, vision=False),
    "z-ai/glm-5.3-flash": _capabilities(1_048_576, vision=False),
    "z-ai/glm-5.4": _capabilities(1_048_576, vision=True),
}

# Hermes's reasoning-effort ladder, weakest first ("none" switches reasoning off).
EFFORT_LADDER: tuple[str, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")

# Each lab's own levels, in Hermes's names. "none" is listed only where the
# model can really stop reasoning. A switch-only model lists one "on" level.
_LEVELS: dict[str, tuple[str, ...]] = {
    "deepseek": ("none", "low", "high", "max"),
    "glm": ("low", "high", "max"),
    "kimi": ("low", "high", "max"),
    "qwen-flash": ("none", "high"),
    "qwen4": ("none", "low", "high", "xhigh"),
    "qwen": ("low", "medium", "xhigh"),
    "edition-deepseek": ("none", "max"),
}

_CATALOG: dict[str, list[str]] = {}


def model_family(model: Any) -> str | None:
    """The reasoning dialect *model* speaks on Lebrel's router, or None when unknown."""
    lab, _, name = str(model or "").strip().lower().partition("/")
    if lab == "deepseek":
        return "deepseek"
    if lab == "z-ai":
        return "glm"
    if lab == "moonshotai":
        return "kimi"
    if lab == "qwen":
        if "flash" in name:
            return "qwen-flash"
        return "qwen4" if name.startswith("qwen4") else "qwen"
    if lab == "lebrel" and name.startswith("deepseek-"):
        return "edition-deepseek"
    return None


def model_levels(model: Any) -> tuple[str, ...] | None:
    """Reasoning levels *model* accepts, in Hermes's names, or None when unknown."""
    family = model_family(model)
    return _LEVELS.get(family) if family else None


def clamp_level(requested: str, supported: tuple[str, ...]) -> str:
    """The supported level nearest below *requested*, else the weakest one; never "none"."""
    if requested in supported:
        return requested
    candidates = [level for level in supported if level != "none"]
    rank = EFFORT_LADDER.index(requested)
    below = [level for level in candidates if EFFORT_LADDER.index(level) < rank]
    return below[-1] if below else candidates[0]


def reasoning_fields(model: Any, reasoning_config: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(extra_body, top_level)`` request fields for *model*'s reasoning.

    Each lab's own dialect, as Lebrel's web chat sends it: DeepSeek ``thinking`` +
    ``reasoning_effort``; GLM ``thinking`` (always enabled) + ``reasoning_effort``;
    Kimi ``reasoning_effort``; Qwen ``enable_thinking`` + ``reasoning_effort``
    (Flash: the switch only). Lebrel's DeepSeek edition reasons when the request
    sets ``thinking: true`` and answers at once otherwise.

    No reasoning config sends nothing, so each model keeps its lab's default. A
    model that cannot stop reasoning gets its lowest level when asked for "none".
    Unknown models send nothing.
    """
    family = model_family(model)
    if family is None or not isinstance(reasoning_config, dict):
        return {}, {}
    supported = _LEVELS[family]
    requested = str(reasoning_config.get("effort") or "").strip().lower()
    if reasoning_config.get("enabled") is False or requested == "none":
        level: str | None = "none" if "none" in supported else clamp_level("none", supported)
    elif requested in EFFORT_LADDER:
        level = clamp_level(requested, supported)
    else:
        level = None  # reasoning on at the lab's default level

    if family == "edition-deepseek":
        return ({}, {}) if level == "none" else ({"thinking": True}, {})
    if family == "qwen-flash":
        return {"enable_thinking": level != "none"}, {}
    effort = {"reasoning_effort": level} if level else {}
    if family == "deepseek":
        if level == "none":
            return {"thinking": {"type": "disabled"}}, {}
        return {"thinking": {"type": "enabled"}}, effort
    if family == "glm":
        return {"thinking": {"type": "enabled"}}, effort
    if family == "kimi":
        return {}, effort
    # qwen4 and qwen
    if level == "none":
        return {"enable_thinking": False}, {}
    return {"enable_thinking": True}, effort


def extract_model_ids(payload: Any) -> list[str]:
    """Unique model ids from an OpenAI ``/models`` payload, Lebrel's own editions first."""
    entries = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(entries, list):
        return []
    ids: list[str] = []
    for entry in entries:
        model_id = entry.get("id") if isinstance(entry, dict) else None
        if isinstance(model_id, str) and model_id.strip() and model_id.strip() not in ids:
            ids.append(model_id.strip())
    return [i for i in ids if i.startswith("lebrel/")] + [i for i in ids if not i.startswith("lebrel/")]


class LebrelProfile(ProviderProfile):
    """Lebrel profile: public catalog discovery, per-lab reasoning fields, a step output cap."""

    def fetch_models(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 8.0,
    ) -> list[str] | None:
        caller = (base_url or "").strip().rstrip("/")
        if caller and caller != BASE_URL:
            # LEBREL_BASE_URL points elsewhere: Hermes's own authenticated fetch.
            return super().fetch_models(api_key=api_key, base_url=base_url, timeout=timeout)
        if "ids" not in _CATALOG:
            ids = _fetch_public_catalog(timeout)
            if not ids:
                return None  # Hermes then offers fallback_models
            _CATALOG["ids"] = ids
        return list(_CATALOG["ids"])

    def invalidate_catalog_cache(self) -> None:
        _CATALOG.clear()

    def get_model_context_length(self, model: str) -> int | None:
        entry = MODEL_CAPABILITIES.get((model or "").strip().lower())
        return int(entry["context_window"]) if entry else None

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
        return model_levels(model)

    def build_api_kwargs_extras(
        self,
        *,
        reasoning_config: dict | None = None,
        **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        return reasoning_fields(context.get("model"), reasoning_config)


def _fetch_public_catalog(timeout: float) -> list[str]:
    request = urllib.request.Request(
        BASE_URL + "/models",
        headers={"Accept": "application/json", "User-Agent": USER_AGENT},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return extract_model_ids(json.loads(response.read().decode("utf-8")))
    except Exception as exc:  # any failure falls back to fallback_models
        logger.debug("lebrel: catalog fetch failed: %s", exc)
        return []


lebrel = LebrelProfile(
    name="lebrel",
    aliases=("lebrel-ai",),
    api_mode="chat_completions",
    display_name="Lebrel",
    description="Lebrel — uncensored and open models, encrypted and verifiable",
    signup_url="https://lebrel.ai/dashboard#keys",
    env_vars=(API_KEY_ENV, BASE_URL_ENV),
    base_url=BASE_URL,
    auth_type="api_key",
    fallback_models=FALLBACK_MODELS,
    default_max_tokens=STEP_OUTPUT_TOKENS,
    # Empty: auxiliary tasks (compression, titles, vision) use the main model,
    # so a conversation on Lebrel's own edition is never summarised elsewhere.
    default_aux_model="",
    model_capabilities=MODEL_CAPABILITIES,
    setup_reasoning_efforts=model_levels,
)

register_provider(lebrel)
