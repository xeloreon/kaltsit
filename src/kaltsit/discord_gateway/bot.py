"""Discord transport: wire :class:`ChatBridge` (and the voice call) to py-cord.

py-cord is imported inside the builder, so tests and non-Discord runs import this
module without the extra, and a missing extra says what to install.
She does not join a voice channel on her own: the model calls ``join_voice`` /
``leave_voice`` when asked (see :class:`kaltsit.discord_gateway.voice.CallControl`).
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Any

from kaltsit.brain.agent import build_agent
from kaltsit.brain.shell import with_approver
from kaltsit.config import Config
from kaltsit.discord_gateway.approval import ApprovalDesk
from kaltsit.discord_gateway.bridge import ChatBridge
from kaltsit.discord_gateway.listen import DiscordListener, make_sink
from kaltsit.discord_gateway.pcm import DISCORD_RATE
from kaltsit.discord_gateway.voice import CallControl, DiscordVoice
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
    call = VoiceCall.attach(config, client, agent)
    desk = ApprovalDesk(client, config.command.approver_id)
    shell = getattr(agent.toolbox, "shell", None)
    if shell is not None:
        # Turns with no approver of their own (voice, /call) ask in a DM.
        shell.remote_approver = desk.approver(None)
        if config.command.approval == "ask" and not config.command.approver_id:
            log.warning("COMMAND_APPROVER_ID is not set: commands asked on Discord are refused")

    @client.event
    async def on_ready() -> None:
        log.info("Discord: logged in as %s", client.user)
        desk.loop = asyncio.get_running_loop()
        if call is not None and call.control.loop is None:
            # on_ready also fires on gateway reconnects: start the poller once.
            call.control.loop = asyncio.get_running_loop()
            client.loop.create_task(call.listen_loop()).add_done_callback(log_loop_end)

    @client.event
    async def on_message(message) -> None:
        if desk.offer(message.author.id, message.channel.id, message.content):
            return  # an answer to "run this command?", not a new turn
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
                where = desk.channel_for(
                    message.channel, is_dm=message.guild is None, author_id=message.author.id
                )
                chunks = await asyncio.to_thread(
                    with_approver, desk.approver(where), bridge.reply, message.content
                )
        except KaltsitError as exc:
            await message.channel.send(f"error: {exc}")
            return
        for chunk in chunks:
            await message.channel.send(chunk)
        if call is not None:
            await call.speak("\n\n".join(chunks))

    return client


class VoiceCall:
    """The voice call: hears utterances, answers through the agent, speaks back.

    One lock covers every spoken turn (heard speech and echoed text replies), so
    she never talks over herself.
    """

    def __init__(
        self, agent: Any, voice: DiscordVoice, listener: DiscordListener, stt: Any
    ) -> None:
        self.agent = agent
        self.voice = voice
        self.listener = listener
        self.stt = stt
        self.control: CallControl  # set by attach(); needs the client
        self._turn = asyncio.Lock()

    @classmethod
    def attach(cls, config: Config, client: Any, agent: Any) -> VoiceCall | None:
        """Build the call and hand ``join_voice``/``leave_voice`` to the model.

        A missing STT/TTS key only costs the call, never the text chat.
        """
        from kaltsit.stt import build_stt
        from kaltsit.tts import build_tts

        if not agent.tools_on:
            log.info(
                "Discord voice: off (join/leave are tools; brain %s has none)", agent.brain.name
            )
            return None
        try:
            voice = DiscordVoice(build_tts(config))
            stt = build_stt(config)
        except KaltsitError as exc:
            log.warning("Discord voice: off: %s", exc)
            return None
        call = cls(agent, voice, DiscordListener(config.audio, config.discord.allowed_ids()), stt)
        call.control = CallControl(
            client,
            voice,
            start_listening=call._start_listening,
            stop_listening=call.listener.clear,
            fallback_channel_id=config.discord.voice_channel_id,
        )
        agent.toolbox.call_control = call.control
        return call

    def _start_listening(self) -> None:
        self.listener.clear()
        feed = self.listener.feed
        self.voice.listen(make_sink(lambda uid, pcm: feed(uid, pcm, time.monotonic())))
        log.info("Discord voice: listening")

    async def speak(self, text: str) -> None:
        """Say ``text`` in the call, if she is in one."""
        async with self._turn:
            await self._say(text)

    async def _say(self, text: str) -> None:
        """Speak with the ears closed, so she never hears herself."""
        if self.voice.voice_client is None:
            return
        self.listener.paused = True
        self.listener.clear()
        try:
            await self.voice.speak(text)
        finally:
            self.listener.clear()
            self.listener.paused = False

    async def answer(self, user_id: int, audio: Any) -> None:
        """One spoken turn. A failure costs this reply only, never the call."""
        stage, heard = "transcribe", ""
        context = f"user={user_id} audio={len(audio) / DISCORD_RATE:.1f}s"
        async with self._turn:
            try:
                heard = await asyncio.to_thread(self.stt.transcribe, audio, DISCORD_RATE)
                heard = (heard or "").strip()
                if not heard:
                    return
                log.info("Discord voice: heard %s: %r", user_id, heard[:120])
                self.control.requester = user_id
                stage = "respond"
                reply = await asyncio.to_thread(self.agent.respond, heard, source="voice")
                stage = "speak"
                await self._say(reply)
            except KaltsitError as exc:
                log.warning(
                    "Discord voice: turn failed at %s (%s heard=%r): %s",
                    stage,
                    context,
                    heard[:80],
                    exc,
                )
            except Exception:
                log.exception(
                    "Discord voice: unexpected error at %s (%s heard=%r); still listening",
                    stage,
                    context,
                    heard[:80],
                )

    async def listen_loop(self) -> None:
        while True:
            await asyncio.sleep(0.2)
            for user_id, audio in self.listener.ready(time.monotonic()):
                await self.answer(user_id, audio)


def log_loop_end(task: asyncio.Task[Any]) -> None:
    """Safety net: the listen loop never returns, so any end is worth an error."""
    if task.cancelled():
        return  # shutdown
    exc = task.exception()
    log.error(
        "Discord voice: listen loop stopped; she will not hear anyone until restart",
        exc_info=exc,
    )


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
