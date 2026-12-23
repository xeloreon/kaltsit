"""VAD state machine. Pure math: chunks are plain Python lists."""

from __future__ import annotations

import unittest

from kaltsit.local_gateway.vad import SpeechSegmenter, VadConfig

LOUD = [0.5] * 10
QUIET = [0.0] * 10


def make_segmenter(**overrides):
    defaults = dict(
        sample_rate=16000,
        chunk_duration=0.1,
        silence_threshold=0.1,
        silence_duration=0.3,
        idle_timeout=0.5,
        max_speech_duration=10.0,
    )
    defaults.update(overrides)
    return SpeechSegmenter(VadConfig(**defaults))


class TestRms(unittest.TestCase):
    def test_silence(self):
        self.assertEqual(SpeechSegmenter.rms(QUIET), 0.0)

    def test_empty(self):
        self.assertEqual(SpeechSegmenter.rms([]), 0.0)

    def test_constant_amplitude(self):
        self.assertAlmostEqual(SpeechSegmenter.rms([0.5, 0.5, 0.5, 0.5]), 0.5)


class TestSegmenter(unittest.TestCase):
    def test_no_speech_stops_at_idle_timeout(self):
        seg = make_segmenter(idle_timeout=0.5)
        stops = [seg.feed(QUIET) for _ in range(5)]
        self.assertEqual(stops, [False, False, False, False, True])
        self.assertFalse(seg.speech_detected)
        self.assertEqual(seg.chunks, [])

    def test_idle_wait_does_not_consume_speech_budget(self):
        """Regression: the old loop capped total wall time, cutting off slow starters."""
        seg = make_segmenter(idle_timeout=0.4, max_speech_duration=2.0)
        for _ in range(3):
            self.assertFalse(seg.feed(QUIET))
        self.assertFalse(seg.feed(LOUD))
        self.assertTrue(seg.speech_detected)
        self.assertFalse(seg.stopped)

    def test_trailing_silence_stops_and_is_included(self):
        seg = make_segmenter(silence_duration=0.3)
        seg.feed(LOUD)
        self.assertFalse(seg.feed(QUIET))
        self.assertFalse(seg.feed(QUIET))
        self.assertTrue(seg.feed(QUIET))
        self.assertEqual(len(seg.chunks), 4)
        self.assertAlmostEqual(seg.duration, 0.4)

    def test_sound_resets_silence_run(self):
        seg = make_segmenter(silence_duration=0.3)
        seg.feed(LOUD)
        seg.feed(QUIET)
        seg.feed(LOUD)  # resets
        self.assertFalse(seg.feed(QUIET))
        self.assertFalse(seg.feed(QUIET))
        self.assertTrue(seg.feed(QUIET))
        self.assertEqual(len(seg.chunks), 6)

    def test_max_speech_duration_caps(self):
        seg = make_segmenter(max_speech_duration=0.5, silence_duration=100.0)
        stops = [seg.feed(LOUD) for _ in range(5)]
        self.assertEqual(stops, [False, False, False, False, True])
        self.assertTrue(seg.stopped)

    def test_feed_after_stop_is_idempotent(self):
        seg = make_segmenter()
        for _ in range(5):
            seg.feed(QUIET)
        self.assertTrue(seg.stopped)
        self.assertTrue(seg.feed(LOUD))
        self.assertEqual(seg.chunks, [])


if __name__ == "__main__":
    unittest.main()
