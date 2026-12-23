"""Voice-activity segmentation as a pure state machine.

No numpy, no sounddevice, no I/O: ``SpeechSegmenter.feed()`` takes any iterable
of samples (list, tuple, numpy array) and decides when recording should stop.
This is what makes the VAD unit-testable on a CPU-only machine.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Protocol


class AudioChunk(Protocol):
    """Anything indexable and iterable as samples: list, tuple, numpy array."""

    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[float]: ...


@dataclass(frozen=True)
class VadConfig:
    sample_rate: int
    chunk_duration: float
    silence_threshold: float
    silence_duration: float
    idle_timeout: float
    max_speech_duration: float


@dataclass
class SpeechSegmenter:
    """Accumulate speech chunks until trailing silence or a duration cap.

    Two independent caps:
      * ``idle_timeout``  — how long to wait for speech to *start*.
      * ``max_speech_duration`` — how long to record once speech has started.
    """

    config: VadConfig
    chunks: list[AudioChunk] = field(default_factory=list)
    speech_detected: bool = False
    stopped: bool = False
    last_level: float = 0.0

    _silence_chunks: int = 0
    _speech_chunks: int = 0
    _idle_chunks: int = 0

    @staticmethod
    def rms(chunk: AudioChunk) -> float:
        """Root-mean-square amplitude. Works on any sized iterable of floats."""
        n = len(chunk)
        if not n:
            return 0.0
        total = 0.0
        for sample in chunk:
            value = float(sample)
            total += value * value
        return math.sqrt(total / n)

    def feed(self, chunk: AudioChunk) -> bool:
        """Consume one chunk. Returns True when recording should stop."""
        if self.stopped:
            return True

        cfg = self.config
        self.last_level = self.rms(chunk)
        has_sound = self.last_level > cfg.silence_threshold

        if not self.speech_detected:
            self._idle_chunks += 1
            if has_sound:
                self.speech_detected = True
                self.chunks.append(chunk)
                self._speech_chunks = 1
                self._silence_chunks = 0
            elif self._idle_chunks * cfg.chunk_duration >= cfg.idle_timeout:
                self.stopped = True
            return self.stopped

        self.chunks.append(chunk)
        self._speech_chunks += 1
        if has_sound:
            self._silence_chunks = 0
        else:
            self._silence_chunks += 1
            if self._silence_chunks * cfg.chunk_duration >= cfg.silence_duration:
                self.stopped = True
                return True

        if self._speech_chunks * cfg.chunk_duration >= cfg.max_speech_duration:
            self.stopped = True
        return self.stopped

    @property
    def duration(self) -> float:
        return len(self.chunks) * self.config.chunk_duration
