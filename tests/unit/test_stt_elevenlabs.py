"""ElevenLabs STT adapter: registration, credential, delegation."""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from kaltsit.config import Config, SttConfig
from kaltsit.stt import ENGINES, build_stt
from kaltsit.stt.elevenlabs import ElevenLabsStt
from kaltsit.utils.errors import ConfigError

AUDIO = np.zeros(160, dtype=np.float32)


class TestAdapter(unittest.TestCase):
    def test_registered_under_elevenlabs(self):
        self.assertIs(ENGINES["elevenlabs"], ElevenLabsStt)

    def test_missing_api_key_rejected(self):
        with self.assertRaises(ConfigError) as ctx:
            ElevenLabsStt(SttConfig(engine="elevenlabs", api_key=""))
        self.assertIn("STT_API_KEY", str(ctx.exception))

    def test_model_from_config_is_used(self):
        with mock.patch("kaltsit.stt.elevenlabs.ElevenLabsSttClient") as client_cls:
            client_cls.return_value.transcribe.return_value = "hi"
            stt = ElevenLabsStt(SttConfig(engine="elevenlabs", model="scribe_v2", api_key="k"))
            self.assertEqual(stt.transcribe(AUDIO, 16000), "hi")
        client_cls.assert_called_once_with("k", model="scribe_v2")
        client_cls.return_value.transcribe.assert_called_once_with(AUDIO, 16000)

    def test_build_stt_wires_the_stt_section(self):
        config = Config.from_env(
            {"STT_API_KEY": "secret", "STT_MODEL": "scribe_v2"},
            load_env_file=False,
            load_config_file=False,
        )
        with mock.patch("kaltsit.stt.elevenlabs.ElevenLabsSttClient"):
            stt = build_stt(config)
        self.assertIsInstance(stt, ElevenLabsStt)
        self.assertEqual(stt.config.model, "scribe_v2")
        self.assertEqual(stt.config.api_key, "secret")


if __name__ == "__main__":
    unittest.main()
