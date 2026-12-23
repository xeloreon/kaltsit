"""One ElevenLabs speech-to-text call (official SDK).

The SDK is imported lazily and is injectable, so this module imports and tests
without the package installed.
"""

from __future__ import annotations

import io
import wave
from typing import Any

import numpy as np

from kaltsit.api.elevenlabs.client import describe_error
from kaltsit.utils.errors import ConfigError, TranscriptionError

DEFAULT_MODEL = "scribe_v1"


def to_wav_bytes(audio: Any, sample_rate: int) -> bytes:
    """Mono float32 samples -> 16-bit WAV bytes (what the endpoint accepts)."""
    samples = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes((samples * 32767).astype("<i2").tobytes())
    return buffer.getvalue()


class ElevenLabsSttClient:
    """Owns the SDK client and the array -> WAV conversion."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_MODEL,
        timeout: float = 60.0,
        client: Any = None,
    ) -> None:
        if not api_key:
            raise ConfigError("ElevenLabsSttClient requires an api_key (STT_API_KEY)")
        self.model = model
        if client is None:
            from elevenlabs.client import ElevenLabs  # pyright: ignore[reportMissingImports]

            client = ElevenLabs(api_key=api_key, timeout=timeout)
        self._client = client

    def transcribe(self, audio: Any, sampling_rate: int = 16000) -> str:
        """Return the transcript of one utterance ("" for empty audio)."""
        if audio is None or len(audio) == 0:
            return ""

        try:
            response = self._client.speech_to_text.convert(
                model_id=self.model,
                file=("audio.wav", to_wav_bytes(audio, sampling_rate)),
            )
        except Exception as exc:
            raise TranscriptionError(
                f"elevenlabs transcription failed{describe_error(exc)}"
            ) from exc

        return (getattr(response, "text", "") or "").strip()
