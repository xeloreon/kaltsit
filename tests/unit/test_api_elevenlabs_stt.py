"""ElevenLabs STT transport: WAV encoding, SDK call shape, error mapping.

The SDK object is injected, so these tests need neither the ``elevenlabs`` extra
nor a network.
"""

from __future__ import annotations

import struct
import unittest

import numpy as np

from kaltsit.api.elevenlabs.stt import ElevenLabsSttClient, to_wav_bytes
from kaltsit.utils.errors import ConfigError, TranscriptionError

SAMPLES = np.array([0.0, 0.5, -0.5, 0.25], dtype=np.float32)


class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeSpeechToText:
    def __init__(self, text="hello there", exc=None):
        self.text = text
        self.exc = exc
        self.calls: list[dict] = []

    def convert(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc is not None:
            raise self.exc
        return FakeResponse(self.text)


class FakeSdk:
    def __init__(self, **kwargs):
        self.speech_to_text = FakeSpeechToText(**kwargs)


class ApiError(Exception):
    def __init__(self, status_code, body):
        super().__init__(body)
        self.status_code = status_code
        self.body = body


class TestWavEncoding(unittest.TestCase):
    def test_header_and_length(self):
        raw = to_wav_bytes(SAMPLES, 16000)
        self.assertTrue(raw.startswith(b"RIFF"))
        self.assertEqual(raw[8:12], b"WAVE")
        self.assertEqual(raw[20:22], struct.pack("<H", 1))  # PCM
        self.assertEqual(raw[22:24], struct.pack("<H", 1))  # mono
        self.assertEqual(raw[24:28], struct.pack("<I", 16000))
        self.assertEqual(raw[34:36], struct.pack("<H", 16))  # 16-bit

    def test_flattens_stereo_like_input(self):
        raw = to_wav_bytes(SAMPLES.reshape(2, 2), 16000)
        self.assertEqual(len(raw), 44 + 4 * 2)


class TestTransport(unittest.TestCase):
    def test_missing_key_rejected(self):
        with self.assertRaises(ConfigError) as ctx:
            ElevenLabsSttClient("")
        self.assertIn("STT_API_KEY", str(ctx.exception))

    def test_empty_audio_skips_the_call(self):
        sdk = FakeSdk()
        self.assertEqual(
            ElevenLabsSttClient("k", client=sdk).transcribe(np.zeros(0, dtype=np.float32)), ""
        )
        self.assertEqual(sdk.speech_to_text.calls, [])

    def test_transcribe_passes_model_and_wav_file(self):
        sdk = FakeSdk(text="  hi there  ")
        text = ElevenLabsSttClient("k", model="scribe_v1", client=sdk).transcribe(SAMPLES, 16000)
        self.assertEqual(text, "hi there")
        call = sdk.speech_to_text.calls[0]
        self.assertEqual(call["model_id"], "scribe_v1")
        filename, payload = call["file"]
        self.assertEqual(filename, "audio.wav")
        self.assertTrue(payload.startswith(b"RIFF"))

    def test_api_error_becomes_transcription_error(self):
        sdk = FakeSdk(exc=ApiError(422, "unsupported audio"))
        with self.assertRaises(TranscriptionError) as ctx:
            ElevenLabsSttClient("k", client=sdk).transcribe(SAMPLES, 16000)
        self.assertIn("HTTP 422", str(ctx.exception))
        self.assertIn("unsupported audio", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
