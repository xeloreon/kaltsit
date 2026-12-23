"""Discord's raw audio format and conversions to and from what STT/TTS use."""

from __future__ import annotations

from typing import Any

import numpy as np

from kaltsit.audio.devices import resample

#: Both directions use exactly this: 48 kHz, 16-bit signed, stereo.
DISCORD_RATE = 48000
DISCORD_CHANNELS = 2


def pcm_for_discord(audio: Any, sample_rate: int, rate: int = DISCORD_RATE) -> bytes:
    """Mono float32 in [-1, 1] (TTS output) -> Discord's raw PCM."""
    mono = resample(np.asarray(audio, dtype=np.float32).reshape(-1), sample_rate, rate)
    stereo = np.repeat(np.clip(mono, -1.0, 1.0)[:, None], DISCORD_CHANNELS, axis=1)
    return (stereo * 32767).astype("<i2").tobytes()


def mono_from_discord(pcm: bytes) -> np.ndarray:
    """Discord's interleaved stereo int16 -> mono float32 in [-1, 1] (STT input)."""
    frame = 2 * DISCORD_CHANNELS
    samples = np.frombuffer(pcm[: len(pcm) - len(pcm) % frame], dtype="<i2")
    return samples.reshape(-1, DISCORD_CHANNELS).mean(axis=1).astype(np.float32) / 32768.0
