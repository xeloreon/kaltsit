"""Discord transport: wire :class:`ChatBridge` (and the voice call) to py-cord.

The discord import lives inside the builder so ``--text``, tests and the voice path
never pay for it, and a missing extra produces a message that says what to install.
She does not join a voice channel on her own: the model calls ``join_voice`` /
``leave_voice`` when asked (see :class:`kaltsit.discord.voice.CallControl`).
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Any

from kaltsit.brain.providers import build_agent
from kaltsit.config import Config
from kaltsit.discord.bridge import ChatBridge
from kaltsit.utils.errors import ConfigError, KaltsitError

log = logging.getLogger(__name__)


def build_client(config: Config, agent: Any = None):
    """The bot; pass ``agent`` to share one Kal'tsit with other front ends.

    py-cord binds the client to the current event loop when it is built, so build it
    on the thread (and loop) that will run it.
    """
    try:
        import discord  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise ConfigError("py-cord is not installed; run `make sync`") from exc

    agent = agent if agent is not None else build_agent(config)
    bridge = ChatBridge(agent, config.discord)
    intents = discord.Intents.default()
    intents.message_content = True
    client = discord.Client(intents=intents)
    call = _attach_call(config, client, agent)
    turn = asyncio.Lock()

    async def say(text: str) -> None:
        """Speak into the call with the ears closed, so she never hears herself."""
        if call is None or call.voice.voice_client is None:
            return
        call.listener.paused = True
        call.listener.clear()
        try:
            await call.voice.speak(text)
        finally:
            call.listener.clear()
            call.listener.paused = False

    async def answer(user_id: int, audio: Any) -> None:
        from kaltsit.discord.listen import DISCORD_RATE

        assert call is not None
        async with turn:
            try:
                heard = await asyncio.to_thread(call.stt.transcribe, audio, DISCORD_RATE)
                heard = (heard or "").strip()
                if not heard:
                    return
                log.info("Discord voice: heard %s: %r", user_id, heard[:120])
                call.control.requester = user_id
                reply = await asyncio.to_thread(agent.respond, heard, source="voice")
            except KaltsitError as exc:
                log.warning("Discord voice: turn failed: %s", exc)
                return
            await say(reply)

    async def listen_loop() -> None:
        assert call is not None
        while True:
            await asyncio.sleep(0.2)
            for user_id, audio in call.listener.ready(time.monotonic()):
                await answer(user_id, audio)

    @client.event
    async def on_ready() -> None:
        log.info("Discord: logged in as %s", client.user)
        if call is not None and call.control.loop is None:
            # on_ready also fires on gateway reconnects: start the poller once.
            call.control.loop = asyncio.get_running_loop()
            client.loop.create_task(listen_loop())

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
        if call is not None:
            call.control.requester = message.author.id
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


class _Call:
    """The voice-call pieces, built once at startup."""

    def __init__(self, voice: Any, listener: Any, stt: Any, control: Any) -> None:
        self.voice = voice
        self.listener = listener
        self.stt = stt
        self.control = control


def _attach_call(config: Config, client: Any, agent: Any) -> _Call | None:
    """Build the voice pieces and hand ``join_voice``/``leave_voice`` to the model.

    A missing STT/TTS key only costs the call, never the text chat.
    """
    from kaltsit.discord.listen import DiscordListener, make_sink
    from kaltsit.discord.voice import CallControl, DiscordVoice
    from kaltsit.stt import build_stt
    from kaltsit.tts import build_tts

    if agent.toolbox is None or config.brain.tools == "off":
        log.info("Discord voice: off (join/leave are tools; needs BRAIN_TOOLS=auto|always)")
        return None
    try:
        voice = DiscordVoice(build_tts(config))
        stt = build_stt(config)
    except KaltsitError as exc:
        log.warning("Discord voice: off: %s", exc)
        return None
    listener = DiscordListener(config.audio, config.discord.allowed_ids())

    def start_listening() -> None:
        listener.clear()
        voice.listen(make_sink(lambda uid, pcm: listener.feed(uid, pcm, time.monotonic())))
        log.info("Discord voice: listening")

    control = CallControl(
        client,
        voice,
        start_listening=start_listening,
        stop_listening=listener.clear,
        fallback_channel_id=config.discord.voice_channel_id,
    )
    agent.toolbox.call_control = control
    return _Call(voice, listener, stt, control)


def run(config: Config) -> None:
    """Blocking entry point used by ``kaltsit --discord``."""
    token = config.discord.require_token()
    build_client(config).run(token)


class BackgroundBot:
    """The bot on its own thread and event loop, beside the terminal console."""

    def __init__(self, config: Config, agent: Any) -> None:
        self.config = config
        self.agent = agent
        self.loop: asyncio.AbstractEventLoop | None = None
        self.client: Any = None
        self._thread: threading.Thread | None = None
        self._task: asyncio.Future[Any] | None = None
        self._built = threading.Event()
        self._error: BaseException | None = None

    def start(self) -> None:
        """Start the bot; raises here if it cannot even be built (token, deps, keys)."""
        token = self.config.discord.require_token()
        self._thread = threading.Thread(
            target=self._main, args=(token,), name="discord", daemon=True
        )
        self._thread.start()
        self._built.wait(timeout=60)
        if self._error is not None:
            raise self._error

    def _main(self, token: str) -> None:
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        try:
            self.client = build_client(self.config, self.agent)
        except BaseException as exc:  # handed to start() on the main thread
            self._error = exc
            self._built.set()
            return
        self._built.set()
        try:
            self.loop.run_until_complete(self._serve(token))
        finally:
            self.loop.close()

    async def _serve(self, token: str) -> None:
        """Run until stopped, then close the client and cancel our own tasks."""
        task = self._task = asyncio.ensure_future(self.client.start(token))
        try:
            await task
        except asyncio.CancelledError:
            pass  # stop() asked for it
        except Exception as exc:  # noqa: BLE001 - a dead bot must not kill the console
            log.error("Discord: stopped: %s", exc)
        if not self.client.is_closed():
            await self.client.close()
        rest = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        for task in rest:
            task.cancel()
        await asyncio.gather(*rest, return_exceptions=True)
        await asyncio.get_running_loop().shutdown_default_executor()

    def stop(self) -> None:
        loop, task = self.loop, self._task
        if loop is None or task is None or loop.is_closed():
            return
        loop.call_soon_threadsafe(task.cancel)
        if self._thread is not None:
            self._thread.join(timeout=15)
