"""Hear a Discord voice channel: per-speaker audio cut into utterances.

Discord only sends packets while someone talks, so trailing silence cannot be
measured from the audio itself; an utterance ends when no *voiced* frame has
arrived for ``silence_duration``. ``UtteranceBuffer`` and ``DiscordListener`` are
pure (inject ``now``) so the cutting rules test without a connection.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import numpy as np

from kaltsit.config import AudioConfig
from kaltsit.discord_gateway.pcm import DISCORD_RATE, mono_from_discord


class UtteranceBuffer:
    """One speaker's audio until they stop talking."""

    def __init__(self, audio: AudioConfig) -> None:
        self.audio = audio
        self.frames: list[np.ndarray] = []
        self.voiced_seconds = 0.0
        self.last_voice: float | None = None

    def feed(self, frame: np.ndarray, now: float) -> None:
        voiced = (
            float(np.sqrt(np.mean(frame * frame))) > self.audio.silence_threshold
            if len(frame)
            else False
        )
        if not voiced and self.last_voice is None:
            return  # nothing said yet: drop leading noise
        self.frames.append(frame)
        if voiced:
            self.voiced_seconds += len(frame) / DISCORD_RATE
            self.last_voice = now

    def pop_if_done(self, now: float) -> np.ndarray | None:
        """The finished utterance, or None while it is still going (or too short)."""
        if self.last_voice is None:
            return None
        length = sum(len(f) for f in self.frames) / DISCORD_RATE
        ended = now - self.last_voice >= self.audio.silence_duration
        if not ended and length < self.audio.max_speech_duration:
            return None
        frames, voiced = self.frames, self.voiced_seconds
        self.frames, self.voiced_seconds, self.last_voice = [], 0.0, None
        if voiced < self.audio.min_speech_duration:
            return None
        return np.concatenate(frames)


class DiscordListener:
    """Collects audio from py-cord's reader thread; the bot polls for utterances."""

    def __init__(self, audio: AudioConfig, allowed: set[int] | None = None) -> None:
        self.audio = audio
        self.allowed = allowed or set()
        # Set by the deafen_self tool. She keeps listening while she speaks, so a
        # follow-up can cut her off; Discord never sends her her own voice.
        self.deafened = False
        self._buffers: dict[int, UtteranceBuffer] = {}
        self._lock = threading.Lock()

    def feed(self, user_id: int, pcm: bytes, now: float) -> None:
        if self.deafened or not pcm:
            return
        if self.allowed and user_id not in self.allowed:
            return
        with self._lock:
            buffer = self._buffers.setdefault(user_id, UtteranceBuffer(self.audio))
            buffer.feed(mono_from_discord(pcm), now)

    def ready(self, now: float) -> list[tuple[int, np.ndarray]]:
        with self._lock:
            done = [(uid, b.pop_if_done(now)) for uid, b in self._buffers.items()]
        return [(uid, audio) for uid, audio in done if audio is not None]

    def talking(self, min_voiced: float) -> list[int]:
        """Who is talking right now, past ``min_voiced`` seconds of speech (no coughs)."""
        with self._lock:
            return [uid for uid, b in self._buffers.items() if b.voiced_seconds >= min_voiced]

    def clear(self) -> None:
        with self._lock:
            self._buffers.clear()


def make_sink(on_audio: Callable[[int, bytes], Any]) -> Any:
    """A py-cord sink that forwards each decoded frame with its speaker's id."""
    import discord  # pyright: ignore[reportMissingImports]

    class ForwardSink(discord.sinks.Sink):
        def write(self, data: Any, user: Any) -> None:  # called on py-cord's reader thread
            user_id: Any = getattr(user, "id", user)
            if user_id is not None:
                on_audio(int(user_id), getattr(data, "pcm", data) or b"")

        def cleanup(self):
            self.finished = True

    return ForwardSink()
