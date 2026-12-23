"""ElevenLabs transport: SDK call shape, PCM decoding, error mapping.

The SDK object is injected, so these tests need neither the ``elevenlabs`` extra
nor a network.
"""

from __future__ import annotations

import struct
import unittest

import numpy as np

from kaltsit.api.elevenlabs import ElevenLabsClient
from kaltsit.api.elevenlabs.client import sample_rate, to_audio
from kaltsit.utils.errors import ConfigError, SynthesisError

PCM = struct.pack("<4h", 0, 16384, -16384, 32767)


class FakeSpeech:
    def __init__(self, chunks=(PCM,), exc=None):
        self.chunks = chunks
        self.exc = exc
        self.calls: list[dict] = []

    def convert(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc is not None:
            raise self.exc
        return iter(self.chunks)


class FakeSdk:
    def __init__(self, **kwargs):
        self.text_to_speech = FakeSpeech(**kwargs)


class ApiError(Exception):
    """Stand-in for elevenlabs.core.api_error.ApiError."""

    def __init__(self, status_code, body):
        super().__init__(body)
        self.status_code = status_code
        self.body = body


class TestTransport(unittest.TestCase):
    def test_missing_key_rejected(self):
        with self.assertRaises(ConfigError) as ctx:
            ElevenLabsClient("")
        self.assertIn("TTS_API_KEY", str(ctx.exception))

    def test_sample_rate_from_format(self):
        self.assertEqual(sample_rate("pcm_22050"), 22050)
        self.assertEqual(ElevenLabsClient("k", client=FakeSdk()).sample_rate, 24000)
        with self.assertRaises(ConfigError):
            sample_rate("bogus")

    def test_pcm_decoding(self):
        audio = to_audio(PCM)
        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(len(audio), 4)
        self.assertAlmostEqual(float(audio[1]), 0.5)
        self.assertAlmostEqual(float(audio[2]), -0.5)

    def test_odd_trailing_byte_is_dropped(self):
        self.assertEqual(len(to_audio(PCM + b"\x00")), 4)

    def test_empty_text_rejected(self):
        sdk = FakeSdk()
        with self.assertRaises(SynthesisError):
            ElevenLabsClient("k", client=sdk).synthesize("   ", voice_id="v", model_id="m")
        self.assertEqual(sdk.text_to_speech.calls, [])

    def test_missing_voice_id_rejected(self):
        with self.assertRaises(ConfigError):
            ElevenLabsClient("k", client=FakeSdk()).synthesize("hi", voice_id="", model_id="m")

    def test_synthesize_passes_sdk_kwargs_and_joins_chunks(self):
        sdk = FakeSdk(chunks=(PCM[:4], PCM[4:]))
        audio, rate = ElevenLabsClient("k", client=sdk).synthesize(
            "hello", voice_id="v1", model_id="eleven_multilingual_v2"
        )
        self.assertEqual(rate, 24000)
        self.assertEqual(len(audio), 4)
        self.assertEqual(
            sdk.text_to_speech.calls,
            [
                {
                    "voice_id": "v1",
                    "text": "hello",
                    "model_id": "eleven_multilingual_v2",
                    "output_format": "pcm_24000",
                }
            ],
        )

    def test_api_error_names_the_status(self):
        sdk = FakeSdk(exc=ApiError(401, "invalid api key"))
        with self.assertRaises(SynthesisError) as ctx:
            ElevenLabsClient("k", client=sdk).synthesize("hi", voice_id="v", model_id="m")
        self.assertIn("HTTP 401", str(ctx.exception))
        self.assertIn("invalid api key", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
