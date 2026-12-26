"""Discord voice input: PCM conversion and how speech is cut into utterances."""

from __future__ import annotations

import unittest

import numpy as np

from kaltsit.config import AudioConfig
from kaltsit.discord_gateway.listen import DiscordListener, UtteranceBuffer
from kaltsit.discord_gateway.pcm import DISCORD_RATE, mono_from_discord

AUDIO = AudioConfig(
    sample_rate=16000,
    channels=1,
    chunk_duration=0.1,
    silence_threshold=0.01,
    silence_duration=1.0,
    idle_timeout=10.0,
    max_speech_duration=5.0,
    warmup_duration=0.0,
    min_speech_duration=0.3,
)

FRAME = 960  # 20 ms at 48 kHz, what Discord sends per packet


def stereo_pcm(level: float, frames: int = FRAME) -> bytes:
    mono = np.full(frames, level, dtype=np.float32)
    return (np.repeat(mono[:, None], 2, axis=1) * 32767).astype("<i2").tobytes()


def speak(listener_or_buffer, seconds: float, level: float, start: float, user: int = 1) -> float:
    """Feed ``seconds`` of 20 ms frames; returns the clock after the last one."""
    now = start
    for _ in range(int(seconds / 0.02)):
        if isinstance(listener_or_buffer, DiscordListener):
            listener_or_buffer.feed(user, stereo_pcm(level), now)
        else:
            listener_or_buffer.feed(mono_from_discord(stereo_pcm(level)), now)
        now += 0.02
    return now


class TestMono(unittest.TestCase):
    def test_stereo_int16_becomes_mono_float(self):
        pcm = np.array([16384, 0, -16384, -16384], dtype="<i2").tobytes()
        np.testing.assert_allclose(mono_from_discord(pcm), [0.25, -0.5])

    def test_a_trailing_partial_frame_is_ignored(self):
        self.assertEqual(len(mono_from_discord(stereo_pcm(0.1, 2) + b"\x01")), 2)


class TestUtteranceBuffer(unittest.TestCase):
    def test_utterance_ends_after_silence_duration(self):
        buffer = UtteranceBuffer(AUDIO)
        now = speak(buffer, 1.0, 0.2, start=0.0)
        self.assertIsNone(buffer.pop_if_done(now + 0.5))  # pause, not finished
        audio = buffer.pop_if_done(now + 1.0)
        assert audio is not None
        self.assertAlmostEqual(len(audio) / DISCORD_RATE, 1.0, places=2)
        self.assertIsNone(buffer.pop_if_done(now + 2.0))  # consumed

    def test_leading_quiet_frames_are_dropped(self):
        buffer = UtteranceBuffer(AUDIO)
        now = speak(buffer, 0.5, 0.001, start=0.0)
        now = speak(buffer, 1.0, 0.2, start=now)
        audio = buffer.pop_if_done(now + 1.0)
        assert audio is not None
        self.assertAlmostEqual(len(audio) / DISCORD_RATE, 1.0, places=2)

    def test_too_short_bursts_are_discarded(self):
        buffer = UtteranceBuffer(AUDIO)
        now = speak(buffer, 0.1, 0.2, start=0.0)  # a cough, under min_speech_duration
        self.assertIsNone(buffer.pop_if_done(now + 1.0))
        self.assertEqual(buffer.frames, [])

    def test_long_speech_is_cut_at_the_cap(self):
        buffer = UtteranceBuffer(AUDIO)
        now = speak(buffer, 5.0, 0.2, start=0.0)
        self.assertIsNotNone(buffer.pop_if_done(now))  # still talking, cut anyway


class TestListener(unittest.TestCase):
    def test_each_speaker_gets_their_own_utterance(self):
        listener = DiscordListener(AUDIO)
        speak(listener, 1.0, 0.2, start=0.0, user=1)
        speak(listener, 1.0, 0.2, start=0.0, user=2)
        self.assertEqual(sorted(uid for uid, _ in listener.ready(3.0)), [1, 2])

    def test_paused_listener_hears_nothing(self):
        listener = DiscordListener(AUDIO)
        listener.paused = True
        speak(listener, 1.0, 0.2, start=0.0)
        self.assertEqual(listener.ready(3.0), [])

    def test_deafened_listener_hears_nothing_even_after_she_speaks(self):
        listener = DiscordListener(AUDIO)
        listener.deafened = True
        listener.paused = True
        listener.paused = False  # what a spoken reply does on the way out
        speak(listener, 1.0, 0.2, start=0.0)
        self.assertEqual(listener.ready(3.0), [])

    def test_only_allowed_users_are_heard(self):
        listener = DiscordListener(AUDIO, allowed={7})
        speak(listener, 1.0, 0.2, start=0.0, user=8)
        speak(listener, 1.0, 0.2, start=0.0, user=7)
        self.assertEqual([uid for uid, _ in listener.ready(3.0)], [7])

    def test_clear_drops_half_heard_speech(self):
        listener = DiscordListener(AUDIO)
        speak(listener, 1.0, 0.2, start=0.0)
        listener.clear()
        self.assertEqual(listener.ready(3.0), [])


if __name__ == "__main__":
    unittest.main()
