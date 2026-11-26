"""The plugin inside a real Hermes Agent: discovery, registry, runtime and transport.

Skipped unless Hermes's source is importable. Run it with the Python that runs
Hermes and the source on the path, for example:

    PYTHONPATH=~/.hermes/hermes-agent <hermes python> -m unittest tests.test_hermes_integration -v

Each run installs the plugin into a throwaway HERMES_HOME, the way
``hermes plugins install`` lays it out ($HERMES_HOME/plugins/lebrel/).
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PLUGIN_FILES = ("__init__.py", "plugin.yaml")

_HOME = tempfile.mkdtemp(prefix="hermes-lebrel-it-")
# Before Hermes is imported, so nothing it caches points at a real home.
os.environ["HERMES_HOME"] = _HOME

try:
    import providers.base  # noqa: F401
except Exception:  # pragma: no cover - Hermes is not on the path
    HERMES = False
else:
    HERMES = True


def setUpModule():
    if not HERMES:
        return
    target = Path(_HOME) / "plugins" / "lebrel"
    target.mkdir(parents=True)
    for name in PLUGIN_FILES:
        shutil.copy2(REPO / name, target / name)
    for name in list(os.environ):
        if name.endswith("_API_KEY"):
            os.environ.pop(name)
    os.environ["LEBREL_API_KEY"] = "test-key-not-real"


def tearDownModule():
    shutil.rmtree(_HOME, ignore_errors=True)


@unittest.skipUnless(HERMES, "Hermes Agent source is not importable")
class HermesIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import providers

        profile = providers.get_provider_profile("lebrel")
        assert profile is not None, "the lebrel profile must be discovered"
        cls.profile = profile

    def test_discovered_from_the_install_folder(self):
        import providers

        self.assertIsNotNone(self.profile)
        self.assertEqual(type(self.profile).__name__, "LebrelProfile")
        self.assertIs(providers.get_provider_profile("lebrel-ai"), self.profile)
        self.assertIn("lebrel", [p.name for p in providers.list_providers()])

    def test_auth_registry_row(self):
        from hermes_cli.auth import PROVIDER_REGISTRY

        row = PROVIDER_REGISTRY["lebrel"]
        self.assertEqual(row.inference_base_url, "https://attested.lebrel.ai/v1")
        self.assertIn("LEBREL_API_KEY", row.api_key_env_vars)

    def test_runtime_resolution(self):
        from hermes_cli.runtime_provider import resolve_runtime_provider

        runtime = resolve_runtime_provider(requested="lebrel")
        self.assertEqual(runtime["provider"], "lebrel")
        self.assertEqual(runtime["base_url"], "https://attested.lebrel.ai/v1")
        self.assertEqual(runtime["api_mode"], "chat_completions")
        self.assertEqual(runtime["api_key"], "test-key-not-real")

    def build(self, model, reasoning_config=None, **params):
        from agent.transports.chat_completions import ChatCompletionsTransport

        return ChatCompletionsTransport().build_kwargs(
            model=model,
            messages=[{"role": "user", "content": "Hi"}],
            tools=[],
            reasoning_config=reasoning_config,
            supports_reasoning=True,
            provider_profile=self.profile,
            provider_name="lebrel",
            base_url=self.profile.base_url,
            # What the agent passes (AIAgent._max_tokens_param) for this endpoint.
            max_tokens_param_fn=lambda value: {"max_tokens": value},
            **params,
        )

    def test_transport_caps_output_and_sends_no_reasoning_by_default(self):
        kw = self.build("deepseek/deepseek-v4-pro")
        self.assertEqual(kw["max_tokens"], 32_768)
        self.assertNotIn("reasoning_effort", kw)
        self.assertNotIn("thinking", kw.get("extra_body", {}))
        self.assertNotIn("reasoning", kw.get("extra_body", {}))

    def test_transport_keeps_the_users_max_tokens(self):
        kw = self.build("deepseek/deepseek-v4-pro", max_tokens=4096)
        self.assertEqual(kw["max_tokens"], 4096)

    def test_transport_sends_each_labs_fields(self):
        kw = self.build("deepseek/deepseek-v4-pro", {"enabled": True, "effort": "medium"})
        self.assertEqual(kw["extra_body"]["thinking"], {"type": "enabled"})
        self.assertEqual(kw["reasoning_effort"], "low")

        kw = self.build("qwen/qwen4-max", {"enabled": False})
        self.assertEqual(kw["extra_body"]["enable_thinking"], False)
        self.assertNotIn("reasoning_effort", kw)

        kw = self.build("lebrel/deepseek-v4.1-flash-uncensored", {"enabled": True, "effort": "ultra"})
        self.assertIs(kw["extra_body"]["thinking"], True)
        self.assertNotIn("reasoning_effort", kw)

    def test_model_metadata_reaches_hermes(self):
        from agent.model_metadata import get_model_context_length

        length = get_model_context_length(
            "lebrel/deepseek-v4.1-flash-uncensored",
            base_url="https://attested.lebrel.ai/v1",
            provider="lebrel",
        )
        self.assertEqual(length, 1_048_544)


if __name__ == "__main__":
    unittest.main()
