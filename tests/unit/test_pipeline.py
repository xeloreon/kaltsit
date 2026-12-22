"""Pipeline orchestration with fakes: no mic, no models, no GPU."""

from __future__ import annotations

import unittest

from kaltsit.brain.agent import KaltsitAgent
from kaltsit.brain.memory import ConversationMemory
from kaltsit.config import default_config
from kaltsit.pipeline import Pipeline
from kaltsit.utils.errors import TranscriptionError

SAMPLE_RATE = 16000


class FakeMic:
    def __init__(self, audio):
        self.audio = audio
        self.calls = 0

    def record(self):
        self.calls += 1
        return self.audio


class FakeStt:
    def __init__(self, text="hello kaltsit", error=None):
        self.text = text
        self.error = error
        self.calls = 0

    def transcribe(self, audio, sampling_rate=16000):
        self.calls += 1
        if self.error:
            raise self.error
        return self.text


class FakeTts:
    def __init__(self, chunks=2):
        self.chunks = chunks
        self.seen = []

    def stream(self, text):
        self.seen.append(text)
        for i in range(self.chunks):
            yield (f"wav{i}", 24000)


class FakeSpeaker:
    def __init__(self):
        self.played = []

    def play(self, audio, sample_rate):
        self.played.append((audio, sample_rate))


class FakeBrain:
    name = "fake"

    def __init__(self, reply="as you wish."):
        self.reply = reply

    def generate(self, messages):
        return self.reply


def build_pipeline(mic_audio=None, stt_error=None, tts_chunks=2, reply="as you wish."):
    config = default_config()
    agent = KaltsitAgent(FakeBrain(reply), ConversationMemory())
    return Pipeline(
        mic=FakeMic(mic_audio if mic_audio is not None else [0.1] * SAMPLE_RATE),
        stt=FakeStt(error=stt_error),
        agent=agent,
        tts=FakeTts(tts_chunks),
        speaker=FakeSpeaker(),
        config=config,
    )


class TestPipeline(unittest.TestCase):
    def test_full_turn(self):
        pipeline = build_pipeline()
        reply = pipeline.run_once()
        self.assertEqual(reply, "as you wish.")
        self.assertEqual(pipeline.tts.seen, ["as you wish."])
        self.assertEqual(len(pipeline.speaker.played), 2)
        self.assertEqual(pipeline.speaker.played[0], ("wav0", 24000))

    def test_empty_recording_skips_everything(self):
        pipeline = build_pipeline(mic_audio=[])
        self.assertIsNone(pipeline.run_once())
        self.assertEqual(pipeline.stt.calls, 0)
        self.assertEqual(pipeline.tts.seen, [])

    def test_too_short_recording_skipped(self):
        pipeline = build_pipeline(mic_audio=[0.1] * int(SAMPLE_RATE * 0.05))
        self.assertIsNone(pipeline.run_once())
        self.assertEqual(pipeline.stt.calls, 0)

    def test_empty_transcript_skips_brain(self):
        pipeline = build_pipeline()
        pipeline.stt.text = "   "
        self.assertIsNone(pipeline.run_once())
        self.assertEqual(pipeline.tts.seen, [])
        self.assertEqual(len(pipeline.agent.memory), 0)

    def test_transcription_error_propagates(self):
        pipeline = build_pipeline(stt_error=TranscriptionError("model exploded"))
        with self.assertRaises(TranscriptionError):
            pipeline.run_once()

    def test_history_accumulates_across_turns(self):
        pipeline = build_pipeline()
        pipeline.run_once()
        pipeline.run_once()
        self.assertEqual(len(pipeline.agent.memory), 2)

    def test_respond_text_bypasses_audio(self):
        pipeline = build_pipeline()
        self.assertEqual(pipeline.respond_text("hi"), "as you wish.")
        self.assertEqual(pipeline.mic.calls, 0)


if __name__ == "__main__":
    unittest.main()
