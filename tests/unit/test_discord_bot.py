"""Discord voice turns: one failed reply never takes the call down."""

from __future__ import annotations

import asyncio
import threading
import unittest
from types import SimpleNamespace

import numpy as np

from kaltsit.brain.interrupts import TurnInterrupted
from kaltsit.config import AudioConfig
from kaltsit.discord_gateway.bot import VoiceCall, log_loop_end, serve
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

    def respond(self, text, *, source, control=None, deliver=None):
        if self.error:
            raise self.error
        self.heard.append(text)
        if deliver is not None:
            deliver("noted")
        return "noted"


def voice_call(stt, agent):
    call = VoiceCall(agent, DiscordVoice(tts=None), DiscordListener(AUDIO_CONFIG), stt)
    call.control = SimpleNamespace(requester=0)  # type: ignore[assignment]
    return call


class FakeVoice:
    def __init__(self):
        self.voice_client = object()
        self.muted = False
        self.spoken: list[str] = []

    async def render(self, text):
        return text

    async def play(self, pcm):
        self.spoken.append(pcm)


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

    def test_muted_she_stays_silent(self):
        self.voice.muted = True
        asyncio.run(self.call.speak("hi"))
        self.assertEqual(self.voice.spoken, [])


class SlowAgent:
    """Holds each turn until it is cancelled or released, like a model mid-call."""

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.answered: list[str] = []
        self.dropped: list[str] = []

    def respond(self, text, *, source, control, deliver):
        self.started.set()
        while not self.release.wait(0.01):
            if control.cancelled:
                self.dropped.append(text)
                raise TurnInterrupted
        control.commit()
        self.answered.append(text)
        return "ok"


class SeqStt:
    def __init__(self, *results):
        self.results = list(results)

    def transcribe(self, audio, sampling_rate):
        return self.results.pop(0)


class TestInterruptMode(unittest.TestCase):
    def test_a_follow_up_drops_the_reply_in_progress_and_answers_both(self):
        agent = SlowAgent()
        call = voice_call(SeqStt("weather in Jakarta?", "and Bandung too"), agent)

        async def main():
            first = asyncio.create_task(call.answer(7, ONE_SECOND))
            await asyncio.to_thread(agent.started.wait, 5)
            second = asyncio.create_task(call.answer(7, ONE_SECOND))
            while not agent.dropped:
                await asyncio.sleep(0.01)
            agent.release.set()
            await asyncio.gather(first, second)

        asyncio.run(main())
        self.assertEqual(agent.dropped, ["weather in Jakarta?"])
        self.assertEqual(agent.answered, ["weather in Jakarta?\nand Bandung too"])

    def test_cutting_in_stops_her_mid_sentence(self):
        call = voice_call(FakeStt(), FakeAgent())
        stopped = []
        call.voice.stop = lambda: stopped.append(True)  # type: ignore[method-assign]
        turn = call.turns.begin(7, "tell me a story")
        call._speaking = turn
        call.interrupt(7)
        call.interrupt(7)  # still talking on the next poll
        self.assertEqual(stopped, [True])
        assert turn is not None
        self.assertTrue(turn.control.cancelled)

    def test_someone_else_talking_does_not_cut_her_off(self):
        call = voice_call(FakeStt(), FakeAgent())
        stopped = []
        call.voice.stop = lambda: stopped.append(True)  # type: ignore[method-assign]
        call._speaking = call.turns.begin(7, "tell me a story")
        call.interrupt(8)
        self.assertEqual(stopped, [])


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


class FakeClient:
    """``start`` runs until cancelled; ``close`` is recorded."""

    def __init__(self, fail_start: Exception | None = None, end_start: bool = False):
        self.started = asyncio.Event()
        self.closed = asyncio.Event()
        self.events: list[str] = []
        self.fail_start = fail_start
        self.end_start = end_start

    async def start(self, token: str) -> None:
        self.started.set()
        self.events.append("start")
        if self.fail_start:
            raise self.fail_start
        if self.end_start:
            return
        await asyncio.Event().wait()

    async def close(self) -> None:
        self.events.append("close")
        self.closed.set()


class TestServe(unittest.TestCase):
    def test_stopping_closes_the_client_while_it_runs(self):
        client = FakeClient()
        stop = asyncio.Event()

        async def main():
            task = asyncio.create_task(serve(client, "token", stop))
            await client.started.wait()
            self.assertNotIn("close", client.events)
            stop.set()
            await asyncio.wait_for(task, 5)

        with self.assertLogs("kaltsit.discord_gateway.bot", level="INFO") as logs:
            asyncio.run(main())
        self.assertEqual(client.events, ["start", "close"])
        self.assertIn("shutting down", "\n".join(logs.output))

    def test_a_startup_failure_ends_the_run(self):
        client = FakeClient(fail_start=RuntimeError("bad token"))

        async def main():
            await serve(client, "token", asyncio.Event())

        with self.assertRaises(RuntimeError):
            asyncio.run(main())
        self.assertNotIn("close", client.events)

    def test_a_clean_end_does_not_call_close(self):
        client = FakeClient(end_start=True)

        async def main():
            await serve(client, "token", asyncio.Event())

        asyncio.run(main())
        self.assertEqual(client.events, ["start"])


if __name__ == "__main__":
    unittest.main()
