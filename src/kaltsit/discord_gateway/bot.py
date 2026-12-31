"""Discord transport: wire :class:`ChatBridge` (and the voice call) to py-cord.

py-cord is imported inside the builder, so tests and non-Discord runs import this
module without the extra, and a missing extra says what to install.
She does not join a voice channel on her own: the model calls ``join_voice`` /
``leave_voice`` when asked (see :class:`kaltsit.discord_gateway.voice.CallControl`).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
import time
from typing import Any

from kaltsit.brain.agent import build_agent
from kaltsit.brain.attachment_limits import MAX_FILES
from kaltsit.brain.documents import (
    MAX_PDF_BYTES,
    Document,
    is_pdf_name,
    pdf_from_bytes,
)
from kaltsit.brain.images import (
    MAX_IMAGE_BYTES,
    Image,
    image_from_bytes,
    media_type_for,
)
from kaltsit.brain.interrupts import Interrupts, Turn, TurnInterrupted
from kaltsit.brain.shell import with_approver
from kaltsit.config import Config
from kaltsit.discord_gateway.approval import ApprovalDesk
from kaltsit.discord_gateway.bridge import ChatBridge, split_message
from kaltsit.discord_gateway.listen import DiscordListener, make_sink
from kaltsit.discord_gateway.pcm import DISCORD_RATE
from kaltsit.discord_gateway.voice import CallControl, DiscordVoice
from kaltsit.scheduler import Job, Target, Worker, use_target
from kaltsit.utils.errors import ConfigError, KaltsitError

log = logging.getLogger(__name__)


async def attachments_from_message(message: Any) -> tuple[list[Image], list[Document]]:
    """The image and PDF attachments of a Discord message (capped by count and size)."""
    images: list[Image] = []
    documents: list[Document] = []
    attachments: list[Any] = list(getattr(message, "attachments", ()) or ())
    candidates: list[tuple[Any, str, bool]] = []
    for attachment in attachments:
        filename = str(getattr(attachment, "filename", "") or "")
        is_image = media_type_for(filename) is not None
        if is_image or is_pdf_name(filename):
            candidates.append((attachment, filename, is_image))
    if len(candidates) > MAX_FILES:
        raise KaltsitError(
            f"too many attachments: {len(candidates)} files (max {MAX_FILES} per message)"
        )
    for attachment, filename, is_image in candidates:
        size = int(getattr(attachment, "size", 0) or 0)
        limit = MAX_IMAGE_BYTES if is_image else MAX_PDF_BYTES
        if size > limit:
            log.warning("Discord: skipping %s: larger than %d MB", filename, limit // 1024 // 1024)
            continue
        try:
            data = await attachment.read()
            if is_image:
                images.append(image_from_bytes(filename, data))
            else:
                documents.append(pdf_from_bytes(filename, data))
        except Exception as exc:  # a bad attachment must not drop the message
            log.warning("Discord: could not read attachment %s: %s", filename, exc)
    return images, documents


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
    # Per channel and author: a follow-up message replaces the reply still in progress.
    texts = Interrupts("Discord text")
    shell = getattr(agent.toolbox, "shell", None)
    if shell is not None:
        # Turns with no approver of their own (voice, /call) ask in a DM.
        shell.remote_approver = desk.approver(None)
        if config.command.approval == "ask" and not config.command.approver_id:
            log.warning("COMMAND_APPROVER_ID is not set: commands asked on Discord are refused")

    scheduler_state: dict[str, Any] = {"loop": None, "worker": None}

    def deliver_scheduled(job: Job) -> None:
        """Run a due schedule's prompt and send the reply to its Discord channel."""
        loop = scheduler_state["loop"]
        if loop is None:
            raise RuntimeError("Discord is not ready")
        with use_target(job.target):
            reply = with_approver(desk.approver(None), agent.respond, job.what, source="chat")
        chunks = split_message(reply)
        channel_id = job.target.channel_id

        async def send() -> None:
            channel = client.get_channel(channel_id)
            if channel is None:
                channel = await client.fetch_channel(channel_id)
            for chunk in chunks:
                await channel.send(chunk)  # pyright: ignore[reportAttributeAccessIssue]

        asyncio.run_coroutine_threadsafe(send(), loop).result(timeout=60)

    @client.event
    async def on_ready() -> None:
        log.info("Discord: logged in as %s", client.user)
        desk.loop = asyncio.get_running_loop()
        scheduler_state["loop"] = desk.loop
        if scheduler_state["worker"] is None:
            worker = Worker("discord", deliver_scheduled)
            worker.start()
            scheduler_state["worker"] = worker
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
        try:
            images, documents = await attachments_from_message(message)
        except KaltsitError as exc:
            log.info("Discord: refused %s's attachments: %s", message.author.display_name, exc)
            await message.channel.send(f"error: {exc}")
            return
        attached = []
        if images:
            attached.append(f"{len(images)} image(s)")
        if documents:
            attached.append(f"{len(documents)} PDF(s)")
        log.info(
            "Discord: %s said %r%s",
            message.author.display_name,
            message.content[:80],
            f" with {', '.join(attached)}" if attached else "",
        )
        if call is not None:
            call.control.requester = message.author.id
        key = (message.channel.id, message.author.id)
        turn = texts.begin(key, message.content, images, documents)
        if turn is None:
            return
        try:
            # The brain call blocks; keep the event loop free for heartbeats.
            async with message.channel.typing():
                where = desk.channel_for(
                    message.channel, is_dm=message.guild is None, author_id=message.author.id
                )
                target = Target(
                    kind="discord",
                    channel_id=message.channel.id,
                    author_id=message.author.id,
                )
                chunks = await asyncio.to_thread(
                    with_approver,
                    desk.approver(where),
                    bridge.reply,
                    turn.text,
                    turn.control,
                    turn.images,
                    turn.documents,
                    target,
                )
        except TurnInterrupted:
            log.info("Discord: reply to %s dropped for a follow-up", message.author.display_name)
            return
        except KaltsitError as exc:
            await message.channel.send(f"error: {exc}")
            return
        finally:
            texts.end(key, turn)
        for chunk in chunks:
            await message.channel.send(chunk)
        if call is not None:
            await call.speak("\n\n".join(chunks))

    return client


class VoiceCall:
    """The voice call: hears utterances, answers through the agent, speaks back.

    One lock covers all her speech (spoken turns and echoed text replies), so she
    never talks over herself; the agent runs the turns themselves one at a time.
    """

    def __init__(
        self, agent: Any, voice: DiscordVoice, listener: DiscordListener, stt: Any
    ) -> None:
        self.agent = agent
        self.voice = voice
        self.listener = listener
        self.stt = stt
        self.control: CallControl  # set by attach(); needs the client
        self._turn = asyncio.Lock()  # speaking: she never talks over herself
        self.turns = Interrupts(
            "Discord voice"
        )  # per speaker: a follow-up replaces the reply in progress
        self._speaking: Turn | None = None
        self._answers: set[asyncio.Task[None]] = set()

    @classmethod
    def attach(cls, config: Config, client: Any, agent: Any) -> VoiceCall | None:
        """Build the call and hand the call tools (join, leave, deafen) to the model.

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
            set_hearing=call._set_hearing,
            fallback_channel_id=config.discord.voice_channel_id,
        )
        agent.toolbox.call_control = call.control
        return call

    def _set_hearing(self, on: bool) -> None:
        self.listener.deafened = not on
        self.listener.clear()
        log.info("Discord voice: %s", "hearing" if on else "deafened")

    def _start_listening(self) -> None:
        self.listener.clear()
        feed = self.listener.feed
        self.voice.listen(make_sink(lambda uid, pcm: feed(uid, pcm, time.monotonic())))
        log.info("Discord voice: listening")

    async def speak(self, text: str) -> None:
        """Say a text-chat reply in the call too, if she is in one and not silent.

        Deafened or muted, she stays silent: the reply already went to the text channel.
        """
        async with self._turn:
            await self._say(text)

    async def _say(self, text: str, turn: Turn | None = None) -> None:
        """Speak ``text``; a follow-up that cancels ``turn`` cuts it off."""
        if self.voice.voice_client is None or self.listener.deafened or self.voice.muted:
            return
        pcm = await self.voice.render(text)
        if turn is not None and turn.control.cancelled:
            return
        self._speaking = turn
        try:
            await self.voice.play(pcm)
        finally:
            self._speaking = None

    async def answer(self, user_id: int, audio: Any) -> None:
        """One spoken turn. A failure costs this reply only, never the call.

        Interrupt mode: the reply is spoken before the turn is recorded, so a
        follow-up from the same person (see ``listen_loop``) drops it, spoken or not,
        and the next turn answers both.
        """
        stage, heard, turn = "transcribe", "", None
        context = f"user={user_id} audio={len(audio) / DISCORD_RATE:.1f}s"
        loop = asyncio.get_running_loop()

        def deliver(reply: str) -> None:  # on the agent's thread, inside the turn
            nonlocal stage
            stage = "speak"
            asyncio.run_coroutine_threadsafe(self._speak_turn(reply, turn), loop).result()

        try:
            heard = await asyncio.to_thread(self.stt.transcribe, audio, DISCORD_RATE)
            heard = (heard or "").strip()
            if heard:
                log.info("Discord voice: heard %s: %r", user_id, heard[:120])
            turn = self.turns.begin(user_id, heard)
            if turn is None:
                return
            self.control.requester = user_id
            stage = "respond"
            await asyncio.to_thread(
                self.agent.respond,
                turn.text,
                source="voice",
                control=turn.control,
                deliver=deliver,
            )
        except TurnInterrupted:
            log.info("Discord voice: reply to %s dropped for a follow-up", user_id)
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
        finally:
            if turn is not None:
                self.turns.end(user_id, turn)

    async def _speak_turn(self, reply: str, turn: Turn | None) -> None:
        async with self._turn:
            await self._say(reply, turn)

    def interrupt(self, user_id: int) -> None:
        """They started talking: cancel their turn in progress and stop her mid-sentence."""
        turn = self.turns.interrupt(user_id)
        if turn is not None and self._speaking is turn:
            self.voice.stop()

    async def listen_loop(self) -> None:
        while True:
            await asyncio.sleep(0.2)
            for user_id in self.listener.talking(self.listener.audio.min_speech_duration):
                self.interrupt(user_id)
            for user_id, audio in self.listener.ready(time.monotonic()):
                # Each utterance is its own task, so a follow-up is heard while a
                # reply is still being worked on; the agent runs turns one at a time.
                task = asyncio.create_task(self.answer(user_id, audio))
                self._answers.add(task)
                task.add_done_callback(self._answers.discard)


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
    """Blocking entry point used by ``kaltsit gateway discord run``."""
    token = config.discord.require_token()

    async def main() -> None:
        client = build_client(config)  # py-cord binds the client to the running loop
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop.set)
            except (NotImplementedError, RuntimeError):
                pass
        await serve(client, token, stop)

    asyncio.run(main())


async def serve(client: Any, token: str, stop: asyncio.Event) -> None:
    """Run the client until ``stop`` is set, then close it cleanly.

    Not ``Client.run``: that one stops the loop on SIGTERM at once, so ``close()``
    races a cancelled websocket and the voice leave never reaches Discord. Here the
    loop keeps running while ``close()`` disconnects voice and closes the gateway
    websocket with code 1000.
    """
    started = asyncio.create_task(client.start(token))
    stopping = asyncio.create_task(stop.wait())
    await asyncio.wait({started, stopping}, return_when=asyncio.FIRST_COMPLETED)
    stopping.cancel()
    if started.done():
        started.result()  # a startup failure (or a clean end) finishes the run
        return
    log.info("Discord: shutting down; leaving voice if she is in a call")
    try:
        await client.close()
    finally:
        started.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await started
