"""ElevenLabs TTS adapter: config validation and sentence-by-sentence streaming."""

from __future__ import annotations

import unittest
from unittest import mock

from kaltsit.config import TtsConfig
from kaltsit.tts import ENGINES, build_tts
from kaltsit.tts.elevenlabs import ElevenLabsTTS
from kaltsit.utils.errors import ConfigError


def config(**overrides) -> TtsConfig:
    values = {
        "engine": "elevenlabs",
        "language": "Auto",
        "pipelined": False,
        "voice_id": "v1",
        "model": "eleven_multilingual_v2",
        "api_key": "key",
    }
    values.update(overrides)
    return TtsConfig(**values)


class TestAdapter(unittest.TestCase):
    def test_registered_under_elevenlabs(self):
        self.assertIs(ENGINES["elevenlabs"], ElevenLabsTTS)

    def test_missing_api_key_rejected(self):
        with self.assertRaises(ConfigError) as ctx:
            ElevenLabsTTS(config(api_key=""))
        self.assertIn("TTS_API_KEY", str(ctx.exception))

    def test_missing_voice_id_rejected(self):
        with self.assertRaises(ConfigError) as ctx:
            ElevenLabsTTS(config(voice_id=""))
        self.assertIn("TTS_VOICE_ID", str(ctx.exception))

    def test_build_tts_uses_the_config_section(self):
        config = _full_config()
        with mock.patch.dict("kaltsit.tts.ENGINES", {"fake": lambda cfg: cfg}):
            self.assertIs(build_tts(config, "fake"), config.tts)

    def test_stream_splits_sentences_in_order(self):
        calls: list[str] = []

        class FakeClient:
            def __init__(self, api_key):
                calls.append(f"init:{api_key}")

            def synthesize(self, text, *, voice_id, model_id):
                calls.append(text)
                return [len(text)], 24000

        with mock.patch("kaltsit.tts.elevenlabs.ElevenLabsClient", FakeClient):
            chunks = list(ElevenLabsTTS(config()).stream("One. Two! Three?"))

        self.assertEqual(calls, ["init:key", "One.", "Two!", "Three?"])
        self.assertEqual([chunk[0] for chunk in chunks], [[4], [4], [6]])

    def test_stream_is_empty_for_blank_text(self):
        class FakeClient:
            def __init__(self, api_key):
                self.api_key = api_key

        with mock.patch("kaltsit.tts.elevenlabs.ElevenLabsClient", FakeClient):
            self.assertEqual(list(ElevenLabsTTS(config()).stream("   ")), [])


def _full_config():
    from kaltsit.config import Config

    return Config.from_env(
        {"TTS_API_KEY": "k", "TTS_VOICE_ID": "v"},
        load_env_file=False,
        load_config_file=False,
    )


if __name__ == "__main__":
    unittest.main()
