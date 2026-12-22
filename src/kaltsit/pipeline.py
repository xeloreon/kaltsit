"""The conversation loop.

Dependencies are injected (mic, stt, agent, tts, speaker), so this module has no
hardware or model imports and can be driven by fakes in tests.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any, Protocol

from kaltsit.brain.agent import KaltsitAgent
from kaltsit.config import Config
from kaltsit.utils.errors import KaltsitError

log = logging.getLogger(__name__)


class Mic(Protocol):
    def record(self) -> Any: ...


class Stt(Protocol):
    def transcribe(self, audio: Any, sampling_rate: int = 16000) -> str: ...


class Tts(Protocol):
    def stream(self, text: str) -> Iterable[tuple[Any, int]]: ...


class Speaker(Protocol):
    def play(self, audio: Any, sample_rate: int) -> None: ...


class Pipeline:
    def __init__(
        self,
        mic: Mic,
        stt: Stt,
        agent: KaltsitAgent,
        tts: Tts,
        speaker: Speaker,
        config: Config,
        *,
        strict: bool = False,
    ) -> None:
        self.mic = mic
        self.stt = stt
        self.agent = agent
        self.tts = tts
        self.speaker = speaker
        self.config = config
        self.strict = strict

    # -- text in, text out -------------------------------------------------

    def respond_text(self, text: str) -> str:
        """One brain turn without audio. Used by ``--text`` and scripts."""
        reply = self.agent.respond(text, source="chat")
        log.info("Kaltsit: %s", reply)
        return reply

    # -- one voice turn ----------------------------------------------------

    def run_once(self) -> str | None:
        """Capture, transcribe, respond, speak. Returns the reply, or None."""
        audio = self.mic.record()
        sampling_rate = self.config.audio.sample_rate

        if audio is None or len(audio) == 0:
            log.info("Didn't catch that — no speech detected.")
            return None

        duration = len(audio) / sampling_rate
        if duration < self.config.audio.min_speech_duration:
            log.info("Too short (%.2fs) — ignoring.", duration)
            return None

        transcript = (self.stt.transcribe(audio, sampling_rate) or "").strip()
        if not transcript:
            log.info("Nothing transcribed — try again.")
            return None

        log.info("You said: %s", transcript)
        reply = self.agent.respond(transcript, source="voice")

        for wav, sample_rate in self.tts.stream(reply):
            self.speaker.play(wav, sample_rate)
        return reply

    # -- loop --------------------------------------------------------------

    def run(self) -> None:
        log.info("Kaltsit is ready (brain=%s). Ctrl-C to exit.", self.agent.brain.name)
        try:
            while True:
                try:
                    self.run_once()
                except KaltsitError as exc:
                    if self.strict:
                        raise
                    log.warning("turn failed: %s", exc)
                    log.debug("details", exc_info=True)
                except Exception:
                    if self.strict:
                        raise
                    # Never silently swallow programming errors: full traceback.
                    log.exception("unexpected error during turn")
        except KeyboardInterrupt:
            log.info("Exiting, bye!")
