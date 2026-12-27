"""Discord voice output: PCM conversion and joining/leaving a call on request."""

from __future__ import annotations

import asyncio
import unittest

import numpy as np

from kaltsit.discord_gateway.pcm import DISCORD_CHANNELS, DISCORD_RATE, pcm_for_discord
from kaltsit.discord_gateway.voice import CallControl, DiscordVoice, pick_channel


class FakeTTS:
    def __init__(self, chunks=None):
        self.chunks = chunks or [(np.zeros(2400, dtype=np.float32), 24000)]
        self.calls: list[str] = []

    def stream(self, text):
        self.calls.append(text)
        return iter(self.chunks)


class TestPcm(unittest.TestCase):
    def test_out_is_48k_stereo_int16(self):
        mono = np.zeros(2400, dtype=np.float32)  # 0.1s at 24 kHz
        pcm = pcm_for_discord(mono, 24000)

        samples = len(pcm) // 2  # int16
        self.assertEqual(samples, DISCORD_RATE // 10 * DISCORD_CHANNELS)

    def test_duration_is_preserved_when_resampling(self):
        one_second = np.zeros(44100, dtype=np.float32)
        pcm = pcm_for_discord(one_second, 44100)
        self.assertAlmostEqual(len(pcm) / 2 / DISCORD_CHANNELS / DISCORD_RATE, 1.0, places=2)

    def test_values_are_clipped_not_wrapped(self):
        pcm = pcm_for_discord(np.array([2.0, -2.0], dtype=np.float32), DISCORD_RATE)
        samples = np.frombuffer(pcm, dtype="<i2")
        self.assertEqual(set(samples.tolist()), {32767, -32767})


class TestVoice(unittest.TestCase):
    def test_speaking_before_joining_does_nothing(self):
        tts = FakeTTS()
        asyncio.run(DiscordVoice(tts).speak("hello"))
        self.assertEqual(tts.calls, [])

    def test_render_uses_the_tts_stream(self):
        tts = FakeTTS()
        voice = DiscordVoice(tts)
        pcm = voice._render("hi there")
        self.assertEqual(tts.calls, ["hi there"])
        self.assertEqual(len(pcm), 1)


class FakeVoiceClient:
    def __init__(self, channel):
        self.channel = channel
        self.recording = True
        self.disconnected = False

    def is_connected(self):
        return not self.disconnected

    def stop_recording(self):
        self.recording = False

    async def disconnect(self):
        self.disconnected = True


class FakeChannel:
    def __init__(self, channel_id, name, members=()):
        self.id = channel_id
        self.name = name
        self.voice_states = {member: object() for member in members}
        self.guild: FakeGuild | None = None

    async def connect(self):
        return FakeVoiceClient(self)


class FakeGuild:
    def __init__(self, *channels):
        self.name = "test server"
        self.voice_channels = list(channels)
        self.voice_states: list[dict] = []
        for channel in channels:
            channel.guild = self

    async def change_voice_state(self, *, channel, self_mute=False, self_deaf=False):
        self.voice_states.append(
            {"channel": channel, "self_mute": self_mute, "self_deaf": self_deaf}
        )


class FakeClient:
    def __init__(self, guilds, extra=()):
        self.guilds = guilds
        self.by_id = {c.id: c for g in guilds for c in g.voice_channels}
        self.by_id.update({c.id: c for c in extra})

    def get_channel(self, channel_id):
        return self.by_id.get(channel_id)

    async def fetch_channel(self, channel_id):
        return self.by_id.get(channel_id)


class TestCallControl(unittest.TestCase):
    def setUp(self):
        self.lounge = FakeChannel(1, "lounge", members=[42])
        self.general = FakeChannel(2, "general")
        self.client = FakeClient([FakeGuild(self.lounge, self.general)])
        self.voice = DiscordVoice(FakeTTS())
        self.events: list[str] = []
        self.control = CallControl(
            self.client,
            self.voice,
            start_listening=lambda: self.events.append("listen"),
            stop_listening=lambda: self.events.append("stop"),
            set_hearing=lambda on: self.events.append("hear" if on else "deaf"),
            fallback_channel_id=2,
        )

    def from_worker(self, method):
        """Call a tool the way the agent does: from a thread, onto the running loop."""

        async def main():
            self.control.loop = asyncio.get_running_loop()
            return await asyncio.to_thread(method)

        return asyncio.run(main())

    def test_pick_channel_finds_the_speaker(self):
        self.assertIs(pick_channel([self.general, self.lounge], 42), self.lounge)
        self.assertIsNone(pick_channel([self.general], 42))

    def test_joins_the_channel_the_requester_is_in(self):
        self.control.requester = 42
        self.assertEqual(self.from_worker(self.control.join), "joined lounge")
        self.assertIs(self.voice.channel, self.lounge)
        self.assertEqual(self.events, ["listen"])

    def test_falls_back_to_the_default_channel(self):
        self.control.requester = 7  # not in any call
        self.assertEqual(self.from_worker(self.control.join), "joined general")

    def test_no_channel_and_no_default_is_an_error(self):
        self.control.fallback_channel_id = 0
        self.control.requester = 7
        self.assertIn("error", self.from_worker(self.control.join))
        self.assertIsNone(self.voice.channel)

    def test_joining_twice_stays_put(self):
        self.control.requester = 42
        self.from_worker(self.control.join)
        self.assertEqual(self.from_worker(self.control.join), "already in lounge")
        self.assertEqual(self.events, ["listen"])

    def test_moving_leaves_the_old_channel_first(self):
        self.control.requester = 7
        self.from_worker(self.control.join)
        old = self.voice.voice_client
        self.control.requester = 42
        self.assertEqual(self.from_worker(self.control.join), "joined lounge")
        self.assertTrue(old.disconnected)
        self.assertEqual(self.events, ["listen", "stop", "hear", "listen"])

    def test_leave_stops_recording_and_disconnects(self):
        self.control.requester = 42
        self.from_worker(self.control.join)
        client = self.voice.voice_client
        self.assertEqual(self.from_worker(self.control.leave), "left lounge")
        self.assertFalse(client.recording)
        self.assertTrue(client.disconnected)
        self.assertIsNone(self.voice.channel)

    def test_leave_when_not_in_a_call(self):
        self.assertEqual(self.from_worker(self.control.leave), "not in a voice channel")

    def test_deafen_sets_the_icon_in_the_same_channel_and_stops_hearing(self):
        self.control.requester = 42
        self.from_worker(self.control.join)
        self.assertIn("deafened", self.from_worker(lambda: self.control.deafen(True)))
        self.assertIn("undeafened", self.from_worker(lambda: self.control.deafen(False)))
        guild = self.lounge.guild
        assert guild is not None
        self.assertEqual(
            guild.voice_states,
            [
                {"channel": self.lounge, "self_mute": False, "self_deaf": True},
                {"channel": self.lounge, "self_mute": False, "self_deaf": False},
            ],
        )
        self.assertEqual(self.events, ["listen", "deaf", "hear"])
        self.assertIs(self.voice.channel, self.lounge)

    def test_deafen_outside_a_call_is_an_error(self):
        self.assertIn("error", self.from_worker(lambda: self.control.deafen(True)))
        self.assertEqual(self.events, [])

    def test_leaving_clears_deafen(self):
        self.control.requester = 42
        self.from_worker(self.control.join)
        self.from_worker(lambda: self.control.deafen(True))
        self.from_worker(self.control.leave)
        self.assertEqual(self.events, ["listen", "deaf", "stop", "hear"])

    def test_before_the_bot_is_ready(self):
        self.assertIn("not ready", self.control.join())

    def test_mute_keeps_the_deafen_flag(self):
        self.control.requester = 42
        self.from_worker(self.control.join)
        self.from_worker(lambda: self.control.deafen(True))
        self.assertIn("muted", self.from_worker(lambda: self.control.mute(True)))
        self.assertTrue(self.voice.muted)
        guild = self.lounge.guild
        assert guild is not None
        self.assertEqual(
            guild.voice_states[-1],
            {"channel": self.lounge, "self_mute": True, "self_deaf": True},
        )
        self.assertIn("unmuted", self.from_worker(lambda: self.control.mute(False)))
        self.assertEqual(
            guild.voice_states[-1],
            {"channel": self.lounge, "self_mute": False, "self_deaf": True},
        )

    def test_deafen_keeps_the_mute_flag(self):
        self.control.requester = 42
        self.from_worker(self.control.join)
        self.from_worker(lambda: self.control.mute(True))
        self.from_worker(lambda: self.control.deafen(True))
        guild = self.lounge.guild
        assert guild is not None
        self.assertEqual(
            guild.voice_states[-1],
            {"channel": self.lounge, "self_mute": True, "self_deaf": True},
        )

    def test_mute_outside_a_call_is_an_error(self):
        self.assertIn("error", self.from_worker(lambda: self.control.mute(True)))

    def test_leaving_clears_mute(self):
        self.control.requester = 42
        self.from_worker(self.control.join)
        self.from_worker(lambda: self.control.mute(True))
        self.from_worker(self.control.leave)
        self.assertFalse(self.voice.muted)

    def test_status_reports_servers_channel_connection_and_everyone(self):
        from types import SimpleNamespace

        self.client.user = SimpleNamespace(id=1)  # type: ignore[attr-defined]
        out = self.from_worker(self.control.status)
        self.assertIn("Servers: test server", out)
        self.assertIn("not in a voice channel", out)

        self.control.requester = 42
        self.from_worker(self.control.join)
        self.from_worker(lambda: self.control.mute(True))
        self.lounge.voice_states = {  # type: ignore[dict-item]
            1: SimpleNamespace(self_mute=True, self_deaf=False, mute=False, deaf=False),
            42: SimpleNamespace(self_mute=False, self_deaf=False, mute=True, deaf=True),
        }
        names = {
            1: SimpleNamespace(display_name="Kal'tsit"),
            42: SimpleNamespace(display_name="ann"),
        }
        self.lounge.guild.get_member = lambda uid: names.get(uid)  # type: ignore[union-attr]
        out = self.from_worker(self.control.status)
        self.assertIn("Voice: in lounge on test server (connected)", out)
        self.assertIn("- Kal'tsit (you): self-muted", out)
        self.assertIn("- ann: server-muted, server-deafened", out)
        self.assertIn("Members in the channel (2):", out)

    def test_status_without_a_voice_state_uses_her_own_flags(self):
        from types import SimpleNamespace

        self.client.user = SimpleNamespace(id=1)  # type: ignore[attr-defined]
        self.control.requester = 42
        self.from_worker(self.control.join)
        self.from_worker(lambda: self.control.deafen(True))
        self.lounge.voice_states = {  # type: ignore[dict-item]
            42: SimpleNamespace(self_mute=False, self_deaf=False, mute=False, deaf=False),
        }
        out = self.from_worker(self.control.status)
        self.assertIn("Your state: self-deafened", out)


if __name__ == "__main__":
    unittest.main()
