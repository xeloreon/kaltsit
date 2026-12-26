"""Discord voice turns: one failed reply never takes the call down."""

from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace

import numpy as np

from kaltsit.config import AudioConfig
from kaltsit.discord_gateway.bot import VoiceCall, log_loop_end
from kaltsit.discord_gateway.listen import DiscordListener
from kaltsit.discord_gateway.voice import DiscordVoice
from kaltsit.utils.errors import TranscriptionError

AUDIO_CONFIG = AudioConfig(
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
ONE_SECOND = np.zeros(48000, dtype=np.float32)


class FakeStt:
    def __init__(self, result="hello", error=None):
        self.result, self.error = result, error

    def transcribe(self, audio, sampling_rate):
        if self.error:
            raise self.error
        return self.result


class FakeAgent:
    def __init__(self, error=None):
        self.error = error
        self.heard: list[str] = []

    def respond(self, text, *, source):
        if self.error:
            raise self.error
        self.heard.append(text)
        return "noted"


def voice_call(stt, agent):
    call = VoiceCall(agent, DiscordVoice(tts=None), DiscordListener(AUDIO_CONFIG), stt)
    call.control = SimpleNamespace(requester=0)  # type: ignore[assignment]
    return call


class FakeVoice:
    def __init__(self):
        self.voice_client = object()
        self.spoken: list[str] = []

    async def speak(self, text):
        self.spoken.append(text)


class TestSpeakChatReplies(unittest.TestCase):
    def setUp(self):
        self.voice = FakeVoice()
        self.call = VoiceCall(FakeAgent(), self.voice, DiscordListener(AUDIO_CONFIG), FakeStt())  # type: ignore[arg-type]

    def test_a_chat_reply_is_also_spoken_in_the_call(self):
        asyncio.run(self.call.speak("hi"))
        self.assertEqual(self.voice.spoken, ["hi"])

    def test_deafened_she_stays_silent(self):
        self.call.listener.deafened = True
        asyncio.run(self.call.speak("hi"))
        self.assertEqual(self.voice.spoken, [])


class TestAnswer(unittest.TestCase):
    def test_a_normal_turn_reaches_the_agent(self):
        agent = FakeAgent()
        asyncio.run(voice_call(FakeStt(), agent).answer(7, ONE_SECOND))
        self.assertEqual(agent.heard, ["hello"])

    def test_known_errors_are_logged_with_the_stage(self):
        call = voice_call(FakeStt(error=TranscriptionError("scribe down")), FakeAgent())
        with self.assertLogs("kaltsit.discord_gateway.bot", level="WARNING") as logs:
            asyncio.run(call.answer(7, ONE_SECOND))
        line = "\n".join(logs.output)
        self.assertIn("at transcribe", line)
        self.assertIn("user=7 audio=1.0s", line)
        self.assertIn("scribe down", line)

    def test_unexpected_errors_are_logged_with_a_traceback_and_do_not_escape(self):
        call = voice_call(FakeStt(), FakeAgent(error=RuntimeError("socket closed")))
        with self.assertLogs("kaltsit.discord_gateway.bot", level="ERROR") as logs:
            asyncio.run(call.answer(7, ONE_SECOND))  # must not raise
        line = "\n".join(logs.output)
        self.assertIn("unexpected error at respond", line)
        self.assertIn("heard='hello'", line)
        self.assertIn("RuntimeError: socket closed", line)  # traceback attached


class TestLoopSafetyNet(unittest.TestCase):
    def finished(self, coro_fn):
        async def main():
            task = asyncio.ensure_future(coro_fn())
            await asyncio.gather(task, return_exceptions=True)
            return task

        return asyncio.run(main())

    def test_a_dead_loop_is_reported(self):
        async def dies():
            raise ValueError("boom")

        with self.assertLogs("kaltsit.discord_gateway.bot", level="ERROR") as logs:
            log_loop_end(self.finished(dies))
        self.assertIn("listen loop stopped", "\n".join(logs.output))
        self.assertIn("ValueError: boom", "\n".join(logs.output))

    def test_cancellation_at_shutdown_is_quiet(self):
        async def main():
            task = asyncio.ensure_future(asyncio.sleep(10))
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            return task

        task = asyncio.run(main())
        with self.assertNoLogs("kaltsit.discord_gateway.bot", level="ERROR"):
            log_loop_end(task)


if __name__ == "__main__":
    unittest.main()
