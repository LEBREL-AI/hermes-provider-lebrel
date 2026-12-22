"""Offline unit tests for the Lebrel Hermes model-provider plugin.

Minimal in-memory stubs stand in for Hermes's ``providers`` and
``providers.base`` modules, so the suite runs with the Python standard library
alone: ``python3 -m unittest discover -s tests -v``.
``test_hermes_integration.py`` runs the same plugin inside a real Hermes.
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import types
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from unittest import mock

PLUGIN = Path(__file__).resolve().parent.parent / "__init__.py"
REGISTERED: list = []
SUPER_FETCHES: list = []


@dataclass
class StubProfile:
    name: str
    api_mode: str = "chat_completions"
    aliases: tuple = ()
    display_name: str = ""
    description: str = ""
    signup_url: str = ""
    env_vars: tuple = ()
    base_url: str = ""
    auth_type: str = "api_key"
    fallback_models: tuple = ()
    default_max_tokens: int | None = None
    default_aux_model: str = ""
    model_capabilities: dict = field(default_factory=dict)
    setup_reasoning_efforts: Callable[[str], Any] | None = None

    def fetch_models(self, *, api_key=None, base_url=None, timeout=8.0):
        SUPER_FETCHES.append({"api_key": api_key, "base_url": base_url})
        return ["from-generic-fetch"]

    def get_max_tokens(self, model):
        return self.default_max_tokens


def load_plugin():
    """Import the plugin against the stubs, then put back whatever Hermes modules were loaded."""
    saved = {name: sys.modules.get(name) for name in ("providers", "providers.base")}
    providers = types.ModuleType("providers")
    setattr(providers, "register_provider", REGISTERED.append)
    base = types.ModuleType("providers.base")
    setattr(base, "ProviderProfile", StubProfile)
    setattr(providers, "base", base)
    sys.modules["providers"] = providers
    sys.modules["providers.base"] = base
    REGISTERED.clear()
    spec = importlib.util.spec_from_file_location("lebrel_plugin_under_test", PLUGIN)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    finally:
        for name, original in saved.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original
    return module


PLUGIN_MODULE = load_plugin()
PROFILE = REGISTERED[0]

LIVE_CATALOG = {
    "object": "list",
    "data": [
        {"id": "deepseek/deepseek-v4-pro", "object": "model"},
        {"id": "deepseek/deepseek-v4.1-flash", "object": "model"},
        {"id": "lebrel/deepseek-v4.1-flash-uncensored", "object": "model"},
        {"id": "qwen/qwen3.8-flash", "object": "model"},
        {"id": "qwen/qwen3.8-flash", "object": "model"},
        {"object": "model"},
        "not-an-entry",
    ],
}


def fake_response(payload):
    response = mock.MagicMock()
    response.read.return_value = json.dumps(payload).encode("utf-8")
    response.__enter__.return_value = response
    return response


def extras(model, reasoning_config):
    return PROFILE.build_api_kwargs_extras(reasoning_config=reasoning_config, model=model)


class RegistrationTests(unittest.TestCase):
    def test_registers_exactly_one_lebrel_profile(self):
        self.assertEqual(len(REGISTERED), 1)
        self.assertEqual(PROFILE.name, "lebrel")
        self.assertEqual(PROFILE.aliases, ("lebrel-ai",))
        self.assertEqual(PROFILE.display_name, "Lebrel")

    def test_endpoint_and_credentials_match_lebrel_docs(self):
        self.assertEqual(PROFILE.base_url, "https://attested.lebrel.ai/v1")
        self.assertEqual(PROFILE.api_mode, "chat_completions")
        self.assertEqual(PROFILE.auth_type, "api_key")
        self.assertEqual(PROFILE.env_vars, ("LEBREL_API_KEY", "LEBREL_BASE_URL"))
        self.assertEqual(PROFILE.signup_url, "https://lebrel.ai/dashboard#keys")

    def test_step_output_cap_when_user_sets_none(self):
        self.assertEqual(PROFILE.default_max_tokens, 32_768)
        self.assertEqual(PROFILE.get_max_tokens("qwen/qwen4-max"), 32_768)

    def test_auxiliary_tasks_stay_on_the_main_model(self):
        self.assertEqual(PROFILE.default_aux_model, "")

    def test_fallback_models_lead_with_lebrels_edition(self):
        self.assertEqual(
            PROFILE.fallback_models,
            (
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
            ),
        )

    def test_every_fallback_model_declares_its_capabilities(self):
        self.assertEqual(set(PROFILE.model_capabilities), set(PROFILE.fallback_models))
        for model, entry in PROFILE.model_capabilities.items():
            with self.subTest(model=model):
                self.assertTrue(entry["supports_tools"])
                self.assertTrue(entry["supports_reasoning"])
                self.assertIsInstance(entry["supports_vision"], bool)
                self.assertGreater(entry["context_window"], 0)

    def test_context_and_vision_follow_lebrels_catalog(self):
        caps = PROFILE.model_capabilities
        self.assertEqual(caps["lebrel/deepseek-v4.1-flash-uncensored"]["context_window"], 1_048_544)
        self.assertEqual(caps["deepseek/deepseek-v4-pro"]["context_window"], 1_048_576)
        self.assertEqual(caps["qwen/qwen4-max"]["context_window"], 1_000_000)
        self.assertFalse(caps["deepseek/deepseek-v4-pro"]["supports_vision"])
        self.assertFalse(caps["z-ai/glm-5.3"]["supports_vision"])
        self.assertEqual(caps["z-ai/glm-5.4"]["context_window"], 1_048_576)
        self.assertTrue(caps["z-ai/glm-5.4"]["supports_vision"])
        self.assertTrue(caps["moonshotai/kimi-k3"]["supports_vision"])
        self.assertEqual(PROFILE.get_model_context_length("QWEN/qwen3.8-flash"), 1_000_000)
        self.assertIsNone(PROFILE.get_model_context_length("lab/unknown-model"))


class CatalogTests(unittest.TestCase):
    def setUp(self):
        PROFILE.invalidate_catalog_cache()
        SUPER_FETCHES.clear()

    def test_reads_public_catalog_without_the_key(self):
        with mock.patch("urllib.request.urlopen", return_value=fake_response(LIVE_CATALOG)) as urlopen:
            ids = PROFILE.fetch_models(api_key="secret-key")
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "https://attested.lebrel.ai/v1/models")
        self.assertIsNone(request.get_header("Authorization"))
        self.assertNotIn("secret-key", json.dumps(dict(request.header_items())))
        self.assertEqual(
            ids,
            ["lebrel/deepseek-v4.1-flash-uncensored", "deepseek/deepseek-v4-pro", "deepseek/deepseek-v4.1-flash", "qwen/qwen3.8-flash"],
        )

    def test_catalog_is_cached_until_refresh(self):
        with mock.patch("urllib.request.urlopen", return_value=fake_response(LIVE_CATALOG)) as urlopen:
            PROFILE.fetch_models()
            PROFILE.fetch_models()
            self.assertEqual(urlopen.call_count, 1)
            PROFILE.invalidate_catalog_cache()
            PROFILE.fetch_models()
            self.assertEqual(urlopen.call_count, 2)

    def test_unreachable_catalog_hands_over_to_fallback_models(self):
        with mock.patch("urllib.request.urlopen", side_effect=OSError("offline")):
            self.assertIsNone(PROFILE.fetch_models())
        with mock.patch("urllib.request.urlopen", return_value=fake_response({"data": []})):
            self.assertIsNone(PROFILE.fetch_models())

    def test_other_base_url_uses_hermes_generic_fetch(self):
        with mock.patch("urllib.request.urlopen") as urlopen:
            ids = PROFILE.fetch_models(api_key="k", base_url="https://staging.example.com/v1")
        urlopen.assert_not_called()
        self.assertEqual(ids, ["from-generic-fetch"])
        self.assertEqual(SUPER_FETCHES, [{"api_key": "k", "base_url": "https://staging.example.com/v1"}])

    def test_default_base_url_with_trailing_slash_is_still_lebrels(self):
        with mock.patch("urllib.request.urlopen", return_value=fake_response(LIVE_CATALOG)):
            ids = PROFILE.fetch_models(base_url="https://attested.lebrel.ai/v1/")
        self.assertEqual(SUPER_FETCHES, [])
        self.assertIn("qwen/qwen3.8-flash", ids)


class ReasoningTests(unittest.TestCase):
    def test_unset_effort_sends_nothing(self):
        for model in PROFILE.fallback_models:
            with self.subTest(model=model):
                self.assertEqual(extras(model, None), ({}, {}))

    def test_unknown_models_send_nothing(self):
        for model in ("mistral/some-model", "lebrel/glm-5.3-flash-uncensored", "", None):
            with self.subTest(model=model):
                self.assertEqual(extras(model, {"enabled": True, "effort": "high"}), ({}, {}))
                self.assertEqual(extras(model, {"enabled": False}), ({}, {}))

    def test_deepseek_uses_thinking_and_effort(self):
        model = "deepseek/deepseek-v4-pro"
        self.assertEqual(extras(model, {"enabled": False}), ({"thinking": {"type": "disabled"}}, {}))
        self.assertEqual(extras(model, {"enabled": True, "effort": "none"}), ({"thinking": {"type": "disabled"}}, {}))
        for requested, sent in (("minimal", "low"), ("low", "low"), ("medium", "low"), ("high", "high"), ("xhigh", "high"), ("max", "max")):
            with self.subTest(requested=requested):
                self.assertEqual(
                    extras(model, {"enabled": True, "effort": requested}),
                    ({"thinking": {"type": "enabled"}}, {"reasoning_effort": sent}),
                )

    def test_glm_always_thinks(self):
        model = "z-ai/glm-5.3"
        self.assertEqual(extras(model, {"enabled": True, "effort": "medium"}), ({"thinking": {"type": "enabled"}}, {"reasoning_effort": "low"}))
        self.assertEqual(extras(model, {"enabled": True, "effort": "max"}), ({"thinking": {"type": "enabled"}}, {"reasoning_effort": "max"}))
        # GLM cannot stop reasoning: "off" asks for its lowest level.
        self.assertEqual(extras(model, {"enabled": False}), ({"thinking": {"type": "enabled"}}, {"reasoning_effort": "low"}))

    def test_kimi_takes_only_the_effort(self):
        model = "moonshotai/kimi-k3.1-pro"
        self.assertEqual(extras(model, {"enabled": True, "effort": "high"}), ({}, {"reasoning_effort": "high"}))
        self.assertEqual(extras(model, {"enabled": True, "effort": "xhigh"}), ({}, {"reasoning_effort": "high"}))
        self.assertEqual(extras(model, {"enabled": False}), ({}, {"reasoning_effort": "low"}))

    def test_qwen_flash_has_only_the_switch(self):
        model = "qwen/qwen3.8-flash"
        self.assertEqual(extras(model, {"enabled": False}), ({"enable_thinking": False}, {}))
        self.assertEqual(extras(model, {"enabled": True, "effort": "low"}), ({"enable_thinking": True}, {}))
        self.assertEqual(extras(model, {"enabled": True, "effort": "max"}), ({"enable_thinking": True}, {}))

    def test_qwen4_max_can_switch_off(self):
        model = "qwen/qwen4-max"
        self.assertEqual(extras(model, {"enabled": False}), ({"enable_thinking": False}, {}))
        self.assertEqual(extras(model, {"enabled": True, "effort": "medium"}), ({"enable_thinking": True}, {"reasoning_effort": "low"}))
        self.assertEqual(extras(model, {"enabled": True, "effort": "max"}), ({"enable_thinking": True}, {"reasoning_effort": "xhigh"}))

    def test_qwen38_max_keeps_thinking_on(self):
        model = "qwen/qwen3.8-max"
        self.assertEqual(extras(model, {"enabled": True, "effort": "medium"}), ({"enable_thinking": True}, {"reasoning_effort": "medium"}))
        self.assertEqual(extras(model, {"enabled": True, "effort": "high"}), ({"enable_thinking": True}, {"reasoning_effort": "medium"}))
        self.assertEqual(extras(model, {"enabled": False}), ({"enable_thinking": True}, {"reasoning_effort": "low"}))

    def test_edition_reasons_only_when_asked(self):
        model = "lebrel/deepseek-v4.1-flash-uncensored"
        self.assertEqual(extras(model, {"enabled": True, "effort": "low"}), ({"thinking": True}, {}))
        self.assertEqual(extras(model, {"enabled": True, "effort": "max"}), ({"thinking": True}, {}))
        self.assertEqual(extras(model, {"enabled": False}), ({}, {}))
        # A future DeepSeek edition takes the same switch.
        self.assertEqual(extras("lebrel/deepseek-v5-flash-uncensored", {"enabled": True, "effort": "high"}), ({"thinking": True}, {}))

    def test_enabled_without_effort_uses_the_labs_default_level(self):
        self.assertEqual(extras("deepseek/deepseek-v4-pro", {"enabled": True}), ({"thinking": {"type": "enabled"}}, {}))
        self.assertEqual(extras("moonshotai/kimi-k3", {"enabled": True}), ({}, {}))
        self.assertEqual(extras("qwen/qwen4-max", {"enabled": True}), ({"enable_thinking": True}, {}))
        self.assertEqual(extras("lebrel/deepseek-v4.1-flash-uncensored", {"enabled": True}), ({"thinking": True}, {}))

    def test_unrecognised_effort_names_fall_back_to_the_labs_default(self):
        self.assertEqual(extras("z-ai/glm-5.3-flash", {"enabled": True, "effort": "turbo"}), ({"thinking": {"type": "enabled"}}, {}))

    def test_declared_levels_per_model(self):
        expected = {
            "deepseek/deepseek-v4.1-flash": ("none", "low", "high", "max"),
            "z-ai/glm-5.3-flash": ("low", "high", "max"),
            "z-ai/glm-5.4": ("low", "high", "max"),
            "moonshotai/kimi-k3": ("low", "high", "max"),
            "qwen/qwen3.8-flash": ("none", "high"),
            "qwen/qwen4-max": ("none", "low", "high", "xhigh"),
            "qwen/qwen3.8-max": ("low", "medium", "xhigh"),
            "lebrel/deepseek-v4.1-flash-uncensored": ("none", "max"),
            "lebrel/glm-5.3-flash-uncensored": None,
            "other/model": None,
        }
        for model, levels in expected.items():
            with self.subTest(model=model):
                self.assertEqual(PROFILE.supported_reasoning_efforts(model), levels)
                self.assertEqual(PROFILE.setup_reasoning_efforts(model), levels)


if __name__ == "__main__":
    unittest.main()
