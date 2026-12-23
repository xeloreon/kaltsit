"""Provider registry and dispatch: unknown names fail clearly, adapters are thin."""

from __future__ import annotations

import importlib.util
import unittest
from unittest import mock

from kaltsit.brain.agent import build_agent
from kaltsit.brain.providers import ENGINES, build_brain
from kaltsit.config import BRAIN_ENGINES, Config
from kaltsit.utils.errors import ConfigError


class TestProviders(unittest.TestCase):
    def test_registry_matches_config(self):
        self.assertEqual(tuple(ENGINES), BRAIN_ENGINES)

    def test_registry_has_all_expected_names(self):
        self.assertEqual(set(ENGINES), {"gemma", "claude", "openrouter", "opencode"})

    def test_default_engine_builds_without_credentials(self):
        # Gemma needs no SDK import or API key at construction time.
        brain = build_brain(Config.from_env({}, load_env_file=False, load_config_file=False))
        self.assertEqual(brain.name, "gemma")

    def test_opencode_engine_uses_zen_defaults(self):
        config = Config.from_env(
            {"BRAIN_ENGINE": "opencode", "BRAIN_API_KEY": "k"},
            load_env_file=False,
            load_config_file=False,
        )
        self.assertEqual(build_brain(config).name, "opencode")

    def test_opencode_requires_brain_api_key(self):
        config = Config.from_env({}, load_env_file=False, load_config_file=False)
        with self.assertRaises(ConfigError) as ctx:
            build_brain(config, "opencode")
        self.assertIn("BRAIN_API_KEY", str(ctx.exception))

    def test_missing_engine_sdk_raises_importerror(self):
        # Simulate the SDK not being installed: None in sys.modules makes
        # `from anthropic import Anthropic` raise ImportError.
        config = Config.from_env(
            {"BRAIN_API_KEY": "key"}, load_env_file=False, load_config_file=False
        )
        with mock.patch.dict("sys.modules", {"anthropic": None}):
            with self.assertRaises(ImportError):
                build_brain(config, "claude")

    @unittest.skipUnless(
        importlib.util.find_spec("anthropic") is not None, "anthropic not installed"
    )
    def test_engine_override_selects_claude(self):
        config = Config.from_env(
            {"BRAIN_API_KEY": "key"}, load_env_file=False, load_config_file=False
        )
        self.assertEqual(build_brain(config, "claude").name, "claude")

    def test_unknown_engine_raises(self):
        config = Config.from_env({}, load_env_file=False, load_config_file=False)
        with self.assertRaises(ConfigError) as ctx:
            build_brain(config, "gpt5")
        self.assertIn("gpt5", str(ctx.exception))

    def test_missing_credentials_raise_config_error(self):
        config = Config.from_env(
            {"BRAIN_ENGINE": "claude"}, load_env_file=False, load_config_file=False
        )
        with self.assertRaises(ConfigError) as ctx:
            build_brain(config)
        self.assertIn("BRAIN_API_KEY", str(ctx.exception))

    def test_build_agent_wires_memory_from_config(self):
        config = Config.from_env(
            {"MEMORY_KEEP_TURNS": "5"},
            load_env_file=False,
        )
        agent = build_agent(config)
        self.assertEqual(agent.memory.max_turns, 5)
        self.assertEqual(agent.brain.name, "gemma")


if __name__ == "__main__":
    unittest.main()
