"""Discord transport: wire :class:`ChatBridge` (and the voice channel) to py-cord.

The discord import lives inside the builder so ``--text``, tests and the voice path
never pay for it, and a missing extra produces a message that says what to install.
"""

from __future__ import annotations

import asyncio
import logging
import time

from kaltsit.brain.providers import build_agent
from kaltsit.chat_bridge import ChatBridge
from kaltsit.config import Config
from kaltsit.errors import ConfigError, KaltsitError

log = logging.getLogger(__name__)


def build_client(config: Config):
    try:
        import discord  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise ConfigError("py-cord is not installed; run `make sync`") from exc

    bridge = ChatBridge(build_agent(config), config.discord)
    voice = listener = stt = None
    if config.discord.voice_channel_id:
        from kaltsit.discord_listen import DiscordListener
        from kaltsit.discord_voice import DiscordVoice
        from kaltsit.stt import build_stt
        from kaltsit.tts import build_tts

        voice = DiscordVoice(build_tts(config), config.discord.voice_channel_id)
        stt = build_stt(config)
        listener = DiscordListener(config.audio, config.discord.allowed_ids())
    turn = asyncio.Lock()
    intents = discord.Intents.default()
    intents.message_content = True
    client = discord.Client(intents=intents)

    async def say(text: str) -> None:
        """Speak into the channel with the ears closed, so she never hears herself."""
        if voice is None or listener is None:
            return
        listener.paused = True
        listener.clear()
        try:
            await voice.speak(text)
        finally:
            listener.clear()
            listener.paused = False

    async def answer(user_id: int, audio) -> None:
        from kaltsit.discord_listen import DISCORD_RATE

        assert stt is not None
        async with turn:
            try:
                heard = (await asyncio.to_thread(stt.transcribe, audio, DISCORD_RATE) or "").strip()
                if not heard:
                    return
                log.info("Discord voice: heard %s: %r", user_id, heard[:120])
                reply = await asyncio.to_thread(bridge.agent.respond, heard, source="voice")
            except KaltsitError as exc:
                log.warning("Discord voice: turn failed: %s", exc)
                return
            await say(reply)

    async def listen_loop() -> None:
        assert listener is not None
        while True:
            await asyncio.sleep(0.2)
            for user_id, audio in listener.ready(time.monotonic()):
                await answer(user_id, audio)

    @client.event
    async def on_ready() -> None:
        log.info("Discord: logged in as %s", client.user)
        if voice is None or listener is None or voice.voice_client is not None:
            return  # on_ready also fires on gateway reconnects: join and listen once
        try:
            await voice.join(client)
        except KaltsitError as exc:
            log.warning("Discord voice: could not join: %s", exc)
            return
        from kaltsit.discord_listen import make_sink

        ears = listener  # narrowed above; the lambda runs on py-cord's thread
        sink = make_sink(lambda uid, pcm: ears.feed(uid, pcm, time.monotonic()))
        voice.listen(sink)
        client.loop.create_task(listen_loop())
        log.info("Discord voice: listening")

    @client.event
    async def on_message(message) -> None:
        if not bridge.accepts(
            author_id=message.author.id,
            is_bot=message.author.bot,
            channel_id=message.channel.id,
            is_dm=message.guild is None,
        ):
            return
        log.info("Discord: %s said %r", message.author.display_name, message.content[:80])
        try:
            # The brain call blocks; keep the event loop free for heartbeats.
            async with message.channel.typing():
                chunks = await asyncio.to_thread(bridge.reply, message.content)
        except KaltsitError as exc:
            await message.channel.send(f"error: {exc}")
            return
        for chunk in chunks:
            await message.channel.send(chunk)
        async with turn:
            await say("\n\n".join(chunks))

    return client


def run(config: Config) -> None:
    """Blocking entry point used by ``kaltsit --discord``."""
    token = config.discord.require_token()
    build_client(config).run(token)
