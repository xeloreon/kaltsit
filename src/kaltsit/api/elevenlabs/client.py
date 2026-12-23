"""One ElevenLabs text-to-speech call, with no knowledge of sentences or memory.

Uses the official SDK (``elevenlabs`` extra). The SDK is imported lazily and is
injectable, so this module imports and tests without the package installed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from kaltsit.utils.errors import ConfigError, SynthesisError

DEFAULT_OUTPUT_FORMAT = "pcm_24000"


def describe_error(exc: Exception) -> str:
    """`` (HTTP 401): <body>`` from an SDK error, for both TTS and STT messages."""
    status = getattr(exc, "status_code", None)
    where = f" (HTTP {status})" if status else ""
    return f"{where}: {getattr(exc, 'body', None) or exc}"


def sample_rate(output_format: str) -> int:
    """``pcm_24000`` -> 24000. The API encodes the rate in the format name."""
    _, _, rate = output_format.partition("_")
    try:
        return int(rate or "")
    except ValueError as exc:
        raise ConfigError(
            f"tts output format must look like pcm_24000, got {output_format!r}"
        ) from exc


def to_audio(raw: bytes) -> np.ndarray:
    """16-bit little-endian PCM bytes -> 1-D float32 array in [-1, 1]."""
    trim = len(raw) - (len(raw) % 2)
    return np.frombuffer(raw[:trim], dtype="<i2").astype(np.float32) / 32768.0


class ElevenLabsClient:
    """Owns the SDK client and the byte -> float32 decoding."""

    def __init__(
        self,
        api_key: str,
        *,
        output_format: str = DEFAULT_OUTPUT_FORMAT,
        timeout: float = 60.0,
        client: Any = None,
    ) -> None:
        if not api_key:
            raise ConfigError("ElevenLabsClient requires an api_key (TTS_API_KEY)")
        self.output_format = output_format
        self.sample_rate = sample_rate(output_format)
        if client is None:
            from elevenlabs.client import ElevenLabs  # pyright: ignore[reportMissingImports]

            client = ElevenLabs(api_key=api_key, timeout=timeout)
        self._client = client

    def synthesize(self, text: str, *, voice_id: str, model_id: str) -> tuple[np.ndarray, int]:
        """Return ``(audio, sample_rate)``: mono float32 in [-1, 1]."""
        if not voice_id:
            raise ConfigError("voice_id is required (ELEVENLABS_VOICE_ID)")
        if not text.strip():
            raise SynthesisError("refusing to synthesize empty text")

        try:
            chunks = self._client.text_to_speech.convert(
                voice_id=voice_id,
                text=text,
                model_id=model_id,
                output_format=self.output_format,
            )
            raw = b"".join(chunks)
        except Exception as exc:
            raise SynthesisError(f"elevenlabs synthesis failed{describe_error(exc)}") from exc

        return to_audio(raw), self.sample_rate
