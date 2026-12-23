"""STT/TTS registries: dispatch by name, credentials named when missing."""

from __future__ import annotations

import dataclasses
import unittest
from unittest import mock

from kaltsit.config import Config, SttConfig
from kaltsit.stt import ENGINES as STT_ENGINE_MAP
from kaltsit.stt import build_stt
from kaltsit.tts import ENGINES as TTS_ENGINE_MAP
from kaltsit.tts import build_tts
from kaltsit.utils.errors import ConfigError


class TestEngines(unittest.TestCase):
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
