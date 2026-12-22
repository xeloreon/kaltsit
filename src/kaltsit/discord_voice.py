"""Join a Discord voice channel on request, speak replies into it, start the recorder.

Hearing lives in :mod:`kaltsit.discord_listen`; this module owns the connection,
the outgoing audio and :class:`CallControl`, which the model drives through the
``join_voice`` / ``leave_voice`` tools.
"""

from __future__ import annotations

import asyncio
import io
import logging
from collections.abc import Callable, Coroutine, Iterable
from typing import Any

import numpy as np

from kaltsit.utils.errors import ConfigError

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


def pick_channel(channels: Iterable[Any], user_id: int) -> Any:
    """The voice channel ``user_id`` is sitting in, or None.

    Reads ``voice_states`` because it is filled without the privileged members intent.
    """
    for channel in channels:
        if user_id in getattr(channel, "voice_states", {}):
            return channel
    return None


class DiscordVoice:
    """One voice connection: joins a channel and speaks reply text into it."""

    def __init__(self, tts: Any) -> None:
        self.tts = tts
        self.voice_client: Any = None

    @property
    def channel(self) -> Any:
        return None if self.voice_client is None else self.voice_client.channel

    async def join(self, channel: Any) -> None:
        if not hasattr(channel, "connect"):
            raise ConfigError(f"{channel!r} is not a voice channel")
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
        if self.voice_client is None:
            return
        if getattr(self.voice_client, "recording", False):
            self.voice_client.stop_recording()
        await self.voice_client.disconnect()
        log.info("Discord voice: left %s", self.voice_client.channel)
        self.voice_client = None


class CallControl:
    """What ``join_voice`` / ``leave_voice`` run.

    Tool calls execute on a worker thread (the brain call is off the event loop), so
    each method hands its coroutine to the bot's loop and waits for the answer.
    ``requester`` is set by the bot before every turn: whoever is talking right now.
    """

    def __init__(
        self,
        client: Any,
        voice: DiscordVoice,
        start_listening: Callable[[], None],
        stop_listening: Callable[[], None],
        fallback_channel_id: int = 0,
    ) -> None:
        self.client = client
        self.voice = voice
        self.start_listening = start_listening
        self.stop_listening = stop_listening
        self.fallback_channel_id = fallback_channel_id
        self.requester = 0
        self.loop: asyncio.AbstractEventLoop | None = None

    def join(self) -> str:
        return self._on_loop(self._join(self.requester))

    def leave(self) -> str:
        return self._on_loop(self._leave())

    def _on_loop(self, coro: Coroutine[Any, Any, str]) -> str:
        if self.loop is None:
            coro.close()
            return "error: the Discord connection is not ready yet"
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout=60)

    async def _join(self, user_id: int) -> str:
        channels = [c for guild in self.client.guilds for c in guild.voice_channels]
        channel = pick_channel(channels, user_id)
        if channel is None and self.fallback_channel_id:
            channel = self.client.get_channel(self.fallback_channel_id)
            if channel is None:
                channel = await self.client.fetch_channel(self.fallback_channel_id)
        if channel is None:
            return "error: the user is not in a voice channel and no default channel is set"
        current = self.voice.channel
        if current is not None and current.id == channel.id:
            return f"already in {channel.name}"
        if current is not None:
            await self._leave()
        await self.voice.join(channel)
        self.start_listening()
        return f"joined {channel.name}"

    async def _leave(self) -> str:
        current = self.voice.channel
        if current is None:
            return "not in a voice channel"
        self.stop_listening()
        await self.voice.leave()
        return f"left {current.name}"
