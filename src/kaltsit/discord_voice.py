"""Join one Discord voice channel, speak replies into it, and start the recorder.

Hearing lives in :mod:`kaltsit.discord_listen`; this module only owns the
connection and the outgoing audio.
"""

from __future__ import annotations

import asyncio
import io
import logging
from typing import Any

import numpy as np

from kaltsit.errors import ConfigError

log = logging.getLogger(__name__)

#: Discord accepts exactly this: 48 kHz, 16-bit signed, stereo.
DISCORD_RATE = 48000
DISCORD_CHANNELS = 2


def pcm_for_discord(audio: Any, sample_rate: int, rate: int = DISCORD_RATE) -> bytes:
    """Convert mono float32 in [-1, 1] to Discord's raw PCM format."""
    mono = np.asarray(audio, dtype=np.float32).reshape(-1)
    if sample_rate != rate and len(mono) > 1:
        count = max(1, int(round(len(mono) * rate / sample_rate)))
        mono = np.interp(
            np.linspace(0, len(mono) - 1, count, dtype=np.float32),
            np.arange(len(mono), dtype=np.float32),
            mono,
        ).astype(np.float32)
    stereo = np.repeat(np.clip(mono, -1.0, 1.0)[:, None], DISCORD_CHANNELS, axis=1)
    return (stereo * 32767).astype("<i2").tobytes()


class DiscordVoice:
    """Joins one channel and speaks reply text into it."""

    def __init__(self, tts: Any, channel_id: int) -> None:
        self.tts = tts
        self.channel_id = channel_id
        self.voice_client: Any = None

    @property
    def enabled(self) -> bool:
        return bool(self.channel_id)

    async def join(self, client: Any) -> None:
        if not self.enabled:
            return
        channel = client.get_channel(self.channel_id)
        if channel is None:
            channel = await client.fetch_channel(self.channel_id)
        if channel is None or not hasattr(channel, "connect"):
            raise ConfigError(f"DISCORD_VOICE_CHANNEL_ID {self.channel_id} is not a voice channel")
        self.voice_client = await channel.connect()
        log.info("Discord voice: joined %s", channel)

    def listen(self, sink: Any) -> None:
        """Start py-cord's recorder into ``sink``; logs if it ever stops on an error."""

        def stopped(exc: Exception | None) -> None:
            if exc is not None:
                log.warning("Discord voice: recording stopped: %s", exc)

        self.voice_client.start_recording(sink, stopped)

    async def speak(self, text: str) -> None:
        """Synthesize and play ``text``; a no-op when the bot is not in a channel."""
        if self.voice_client is None or not text.strip():
            return
        pcm = b"".join(await asyncio.to_thread(self._render, text))
        if pcm:
            await self._play(pcm)

    def _render(self, text: str) -> list[bytes]:
        return [pcm_for_discord(audio, rate) for audio, rate in self.tts.stream(text)]

    async def _play(self, pcm: bytes) -> None:
        import discord  # pyright: ignore[reportMissingImports]
        from discord.opus import is_loaded, load_opus

        if not is_loaded():
            # discord.py looks for "opus", which many distros only ship as .so.0.
            for name in ("libopus.so.0", "libopus.so", "opus"):
                try:
                    load_opus(name)
                    break
                except Exception:  # noqa: BLE001 - try the next name
                    continue
            else:
                raise ConfigError("libopus not found; install it (Debian/Ubuntu: libopus0)")

        self.voice_client.play(discord.PCMAudio(io.BytesIO(pcm)))
        while self.voice_client.is_playing():
            await asyncio.sleep(0.1)

    async def leave(self) -> None:
        if self.voice_client is not None:
            await self.voice_client.disconnect()
            self.voice_client = None
