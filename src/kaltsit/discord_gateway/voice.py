"""Join a Discord voice channel on request, speak replies into it, start the recorder.

Hearing lives in :mod:`kaltsit.discord_gateway.listen`; this module owns the connection,
the outgoing audio and :class:`CallControl`, which the model drives through the
``join_voice`` / ``leave_voice`` / ``mute_self`` / ``deafen_self`` / ``voice_status``
tools.
"""

from __future__ import annotations

import asyncio
import io
import logging
from collections.abc import Callable, Coroutine, Iterable
from typing import Any

from kaltsit.discord_gateway.pcm import pcm_for_discord
from kaltsit.utils.errors import ConfigError

log = logging.getLogger(__name__)


def pick_channel(channels: Iterable[Any], user_id: int) -> Any:
    """The voice channel ``user_id`` is sitting in, or None.

    Reads ``voice_states`` because it is filled without the privileged members intent.
    """
    for channel in channels:
        if user_id in getattr(channel, "voice_states", {}):
            return channel
    return None


def flags(
    *,
    self_muted: bool = False,
    self_deafened: bool = False,
    server_muted: bool = False,
    server_deafened: bool = False,
) -> str:
    """Mute/deafen flags in plain words."""
    parts = [
        label
        for value, label in (
            (self_muted, "self-muted"),
            (self_deafened, "self-deafened"),
            (server_muted, "server-muted"),
            (server_deafened, "server-deafened"),
        )
        if value
    ]
    return ", ".join(parts) if parts else "no mute/deafen"


def member_flags(state: Any) -> str:
    return flags(
        self_muted=getattr(state, "self_mute", False),
        self_deafened=getattr(state, "self_deaf", False),
        server_muted=getattr(state, "mute", False),
        server_deafened=getattr(state, "deaf", False),
    )


class DiscordVoice:
    """One voice connection: join/leave, play replies, start the recorder."""

    def __init__(self, tts: Any) -> None:
        self.tts = tts
        self.voice_client: Any = None
        self.deafened = False  # her own self_deaf, mirrored for status and change_voice_state
        self.muted = False  # her own self_mute

    @property
    def channel(self) -> Any:
        return None if self.voice_client is None else self.voice_client.channel

    async def join(self, channel: Any) -> None:
        if not hasattr(channel, "connect"):
            raise ConfigError(f"{channel!r} is not a voice channel")
        self.voice_client = await channel.connect()
        self.deafened = False
        self.muted = False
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
        await self.play(await self.render(text))

    async def render(self, text: str) -> bytes:
        return b"".join(await asyncio.to_thread(self._render, text))

    def _render(self, text: str) -> list[bytes]:
        return [pcm_for_discord(audio, rate) for audio, rate in self.tts.stream(text)]

    def stop(self) -> None:
        """Cut off what she is saying; ``play`` then returns."""
        if self.voice_client is not None and self.voice_client.is_playing():
            self.voice_client.stop()

    async def play(self, pcm: bytes) -> None:
        if self.voice_client is None or not pcm:
            return
        import discord  # pyright: ignore[reportMissingImports]
        from discord.opus import is_loaded, load_opus

        if not is_loaded():
            # py-cord looks for "opus"; Debian/Ubuntu only ship libopus.so.0.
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

    async def set_deafened(self, on: bool) -> None:
        """Show (or clear) her deafen icon; the channel must be passed or she disconnects.

        Both flags go in the update: py-cord's defaults would otherwise clear the other.
        """
        self.deafened = on
        await self._voice_state(self_muted=self.muted, self_deaf=on)

    async def set_muted(self, on: bool) -> None:
        """Show (or clear) her mute icon, keeping her deafen flag as it is."""
        self.muted = on
        await self._voice_state(self_muted=on, self_deaf=self.deafened)

    async def _voice_state(self, *, self_muted: bool, self_deaf: bool) -> None:
        channel = self.voice_client.channel
        await channel.guild.change_voice_state(
            channel=channel, self_mute=self_muted, self_deaf=self_deaf
        )

    async def leave(self) -> None:
        if self.voice_client is None:
            return
        if getattr(self.voice_client, "recording", False):
            self.voice_client.stop_recording()
        await self.voice_client.disconnect()
        log.info("Discord voice: left %s", self.voice_client.channel)
        self.voice_client = None
        self.deafened = False
        self.muted = False


class CallControl:
    """What the call tools run: ``join_voice``, ``leave_voice``, ``mute_self``,
    ``deafen_self``, ``voice_status``.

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
        set_hearing: Callable[[bool], None],
        fallback_channel_id: int = 0,
    ) -> None:
        self.client = client
        self.voice = voice
        self.start_listening = start_listening
        self.stop_listening = stop_listening
        self.set_hearing = set_hearing
        self.fallback_channel_id = fallback_channel_id
        self.requester = 0
        self.loop: asyncio.AbstractEventLoop | None = None

    def join(self) -> str:
        return self._on_loop(self._join(self.requester))

    def leave(self) -> str:
        return self._on_loop(self._leave())

    def deafen(self, on: bool) -> str:
        return self._on_loop(self._deafen(on))

    def mute(self, on: bool) -> str:
        return self._on_loop(self._mute(on))

    def status(self) -> str:
        return self._on_loop(self._status())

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
        self.set_hearing(True)
        await self.voice.leave()
        return f"left {current.name}"

    async def _deafen(self, on: bool) -> str:
        if self.voice.channel is None:
            return "error: not in a voice channel"
        await self.voice.set_deafened(on)
        self.set_hearing(not on)
        if on:
            return "deafened: no longer hearing the call (undeafen can be asked in text)"
        return "undeafened: hearing the call again"

    async def _mute(self, on: bool) -> str:
        if self.voice.channel is None:
            return "error: not in a voice channel"
        await self.voice.set_muted(on)
        if on:
            return "muted: silent in the call, still hearing it (unmute can be asked in text)"
        return "unmuted: speaking in the call again"

    async def _status(self) -> str:
        """Who she is, where she is, who else is there and everyone's flags."""
        guilds = list(self.client.guilds)
        lines = ["Servers: " + (", ".join(g.name for g in guilds) if guilds else "none")]
        channel = self.voice.channel
        vc = self.voice.voice_client
        if channel is None or vc is None:
            lines.append("Voice: not in a voice channel")
            return "\n".join(lines)
        guild = channel.guild
        connected = vc.is_connected() if hasattr(vc, "is_connected") else True
        state_word = "connected" if connected else "not connected (joining or reconnecting)"
        lines.append(f"Voice: in {channel.name} on {guild.name} ({state_word})")
        members = dict(getattr(channel, "voice_states", {}) or {})
        me = getattr(self.client, "user", None)
        my_state = members.get(me.id) if me is not None else None
        if my_state is not None:
            own = member_flags(my_state)
        else:
            own = flags(self_muted=self.voice.muted, self_deafened=self.voice.deafened)
        lines.append(f"Your state: {own}")
        lines.append(f"Members in the channel ({len(members)}):")
        for user_id, state in members.items():
            member = guild.get_member(user_id) if hasattr(guild, "get_member") else None
            name = getattr(member, "display_name", None) or f"user {user_id}"
            who = " (you)" if me is not None and user_id == me.id else ""
            lines.append(f"- {name}{who}: {member_flags(state)}")
        return "\n".join(lines)
