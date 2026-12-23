"""Bounded conversation memory."""

from __future__ import annotations

import unittest

from kaltsit.brain.memory import ConversationMemory


class TestMemory(unittest.TestCase):
    def test_empty(self):
        memory = ConversationMemory()
        self.assertEqual(memory.messages(), [])
        self.assertEqual(len(memory), 0)

    def test_messages_are_real_turns(self):
        memory = ConversationMemory()
        memory.add("hi", "hello")
        self.assertEqual(
            memory.messages(),
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ],
        )

    def test_max_turns_drops_oldest(self):
        memory = ConversationMemory(max_turns=3)
        for i in range(5):
            memory.add(f"u{i}", f"a{i}")
        self.assertEqual(len(memory), 3)
        self.assertEqual(memory.messages()[0]["content"], "u2")
        self.assertEqual(memory.messages()[-1]["content"], "a4")

    def test_no_char_cap_only_turn_cap(self):
        memory = ConversationMemory(max_turns=2)
        memory.add("x" * 50_000, "y" * 50_000)
        self.assertEqual(len(memory), 1)

    def test_ordering_preserved(self):
        memory = ConversationMemory()
        memory.add("first", "1")
        memory.add("second", "2")
        contents = [m["content"] for m in memory.messages()]
        self.assertEqual(contents, ["first", "1", "second", "2"])


if __name__ == "__main__":
    unittest.main()
