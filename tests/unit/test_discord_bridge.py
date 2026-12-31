"""Chat-side rules: who the bot answers, and how a reply is split."""

from __future__ import annotations

import unittest

from kaltsit.brain.images import Image
from kaltsit.brain.interrupts import TurnControl
from kaltsit.config import DiscordConfig
from kaltsit.discord_gateway.bridge import MAX_MESSAGE, ChatBridge, split_message


class FakeAgent:
    def __init__(self, reply="ok"):
        self.reply_text = reply
        self.calls: list[tuple[str, str]] = []

    def respond(self, text, *, source="chat", control=None):
        self.calls.append((text, source))
        return self.reply_text


class TestSplit(unittest.TestCase):
    def test_short_reply_is_one_chunk(self):
        self.assertEqual(split_message("hello"), ["hello"])

    def test_empty_reply_produces_nothing(self):
        self.assertEqual(split_message("   "), [])

    def test_long_reply_is_split_under_the_limit(self):
        text = ("word " * 900).strip()  # 4499 chars
        chunks = split_message(text, limit=MAX_MESSAGE)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= MAX_MESSAGE for chunk in chunks))
        self.assertEqual(" ".join(chunks).split(), text.split())  # nothing lost

    def test_splits_prefer_paragraph_boundaries(self):
        text = "first paragraph\n\nsecond paragraph that is long"
        self.assertEqual(
            split_message(text, limit=40),
            ["first paragraph", "second paragraph that is long"],
        )

    def test_a_single_long_word_is_cut_at_the_limit(self):
        chunks = split_message("x" * 30, limit=10)
        self.assertEqual(chunks, ["x" * 10, "x" * 10, "x" * 10])


class TestReplyImages(unittest.TestCase):
    def test_images_are_handed_to_the_agent(self):
        class ImageAgent:
            seen = None

            def respond(self, text, *, source="chat", control=None, images=None):
                self.seen = images
                return "ok"

        agent = ImageAgent()
        picture = Image("cat.png", "image/png", b"png")
        ChatBridge(agent, DiscordConfig()).reply("what?", TurnControl(), [picture])
        self.assertEqual(agent.seen, [picture])


class TestAccepts(unittest.TestCase):
    def bridge(self, channel_id=0, allowed=""):
        return ChatBridge(FakeAgent(), DiscordConfig(channel_id=channel_id, allowed_users=allowed))

    def test_bots_are_ignored(self):
        self.assertFalse(self.bridge().accepts(author_id=1, is_bot=True, channel_id=5, is_dm=True))

    def test_dms_are_accepted(self):
        self.assertTrue(self.bridge().accepts(author_id=1, is_bot=False, channel_id=5, is_dm=True))

    def test_guild_channels_are_ignored_without_a_configured_channel(self):
        self.assertFalse(
            self.bridge().accepts(author_id=1, is_bot=False, channel_id=5, is_dm=False)
        )

    def test_only_the_configured_channel_is_answered(self):
        bridge = self.bridge(channel_id=42)
        self.assertTrue(bridge.accepts(author_id=1, is_bot=False, channel_id=42, is_dm=False))
        self.assertFalse(bridge.accepts(author_id=1, is_bot=False, channel_id=7, is_dm=False))

    def test_allowed_users_are_enforced_even_in_the_right_place(self):
        bridge = self.bridge(channel_id=42, allowed="7, 9")
        self.assertEqual(bridge.allowed, {7, 9})
        self.assertTrue(bridge.accepts(author_id=9, is_bot=False, channel_id=42, is_dm=False))
        self.assertFalse(bridge.accepts(author_id=8, is_bot=False, channel_id=42, is_dm=False))


class TestReply(unittest.TestCase):
    def test_reply_uses_the_chat_style_and_splits(self):
        agent = FakeAgent(reply="y" * (MAX_MESSAGE + 50))
        chunks = ChatBridge(agent, DiscordConfig()).reply("hello", TurnControl())
        self.assertEqual(agent.calls, [("hello", "chat")])
        self.assertEqual(len(chunks), 2)
        self.assertTrue(all(len(chunk) <= MAX_MESSAGE for chunk in chunks))


if __name__ == "__main__":
    unittest.main()
