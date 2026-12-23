"""Provider registry and dispatch: unknown names fail clearly, adapters are thin."""

from __future__ import annotations

import dataclasses
import importlib.util
import unittest
from unittest import mock

from kaltsit.brain.agent import build_agent
from kaltsit.brain.providers import ENGINES, build_brain
from kaltsit.config import BRAIN_ENGINES, STT_ENGINES, TTS_ENGINES, Config, SttConfig
from kaltsit.stt import ENGINES as STT_ENGINE_MAP
from kaltsit.stt import build_stt
from kaltsit.tts import ENGINES as TTS_ENGINE_MAP
from kaltsit.tts import build_tts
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


class TestEngines(unittest.TestCase):
    def test_registries_match_config(self):
        self.assertEqual(tuple(STT_ENGINE_MAP), STT_ENGINES)
        self.assertEqual(tuple(TTS_ENGINE_MAP), TTS_ENGINES)

    def test_build_stt_reports_the_missing_key(self):
        config = Config.from_env({}, load_env_file=False, load_config_file=False)
        with self.assertRaises(ConfigError) as ctx:
            build_stt(config)
        self.assertIn("STT_API_KEY", str(ctx.exception))

    def test_build_tts_reports_the_missing_elevenlabs_key(self):
        config = Config.from_env({}, load_env_file=False, load_config_file=False)
        with self.assertRaises(ConfigError) as ctx:
            build_tts(config)
        self.assertIn("TTS_API_KEY", str(ctx.exception))

    def test_registered_stt_engine_gets_the_generic_api_key(self):
        class ApiStt:
            def __init__(self, cfg):
                self.key = cfg.require_api_key()

        config = Config.from_env(
            {"STT_API_KEY": "secret"}, load_env_file=False, load_config_file=False
        )
        config = dataclasses.replace(config, stt=dataclasses.replace(config.stt, engine="fake"))
        with mock.patch.dict(STT_ENGINE_MAP, {"fake": ApiStt}):
            self.assertEqual(build_stt(config).key, "secret")

    def test_require_api_key_names_the_env_var(self):
        with self.assertRaises(ConfigError) as ctx:
            SttConfig(engine="x", api_key="").require_api_key()
        self.assertIn("STT_API_KEY", str(ctx.exception))

    def test_dispatch_uses_the_registry_not_a_branch(self):
        class FakeTts:
            def __init__(self, cfg):
                self.cfg = cfg

        class FakeStt:
            def __init__(self, cfg):
                self.cfg = cfg

        with (
            mock.patch.dict(TTS_ENGINE_MAP, {"fake": FakeTts}),
            mock.patch.dict(STT_ENGINE_MAP, {"fake": FakeStt}),
        ):
            config = Config.from_env({}, load_env_file=False, load_config_file=False)
            self.assertIsInstance(build_tts(config, "FAKE"), FakeTts)
            self.assertIsInstance(build_stt(config, "fake"), FakeStt)


if __name__ == "__main__":
    unittest.main()
