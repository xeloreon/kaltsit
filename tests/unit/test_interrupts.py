"""Interrupt mode: the per-person turn table and the agent's checkpoints."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kaltsit.brain.agent import KaltsitAgent
from kaltsit.brain.documents import Document
from kaltsit.brain.images import Image
from kaltsit.brain.interrupts import Interrupts, TurnControl, TurnInterrupted
from kaltsit.brain.store import TurnStore
from kaltsit.utils.errors import ProviderError


class TestInterrupts(unittest.TestCase):
    def setUp(self):
        self.turns = Interrupts("test")

    def test_a_follow_up_folds_in_the_unfinished_turn(self):
        first = self.turns.begin("me", "weather in Jakarta?")
        second = self.turns.begin("me", "and Bandung too")
        assert first is not None and second is not None
        self.assertTrue(first.control.cancelled)
        self.assertEqual(second.text, "weather in Jakarta?\nand Bandung too")

    def test_a_follow_up_keeps_both_turns_images(self):
        first_pic = Image("a.png", "image/png", b"1")
        second_pic = Image("b.png", "image/png", b"2")
        first = self.turns.begin("me", "look", [first_pic])
        second = self.turns.begin("me", "and this", [second_pic])
        assert first is not None and second is not None
        self.assertEqual(second.images, [first_pic, second_pic])
        self.assertEqual(second.text, "look\nand this")

    def test_a_follow_up_keeps_both_turns_documents(self):
        first_doc = Document("a.pdf", "one")
        second_doc = Document("b.pdf", "two")
        first = self.turns.begin("me", "read", [], [first_doc])
        second = self.turns.begin("me", "and this", [], [second_doc])
        assert first is not None and second is not None
        self.assertEqual(second.documents, [first_doc, second_doc])
        self.assertEqual(second.text, "read\nand this")

    def test_a_pdf_without_text_starts_a_turn(self):
        doc = Document("a.pdf", "one")
        turn = self.turns.begin("me", "", None, [doc])
        assert turn is not None
        self.assertEqual(turn.documents, [doc])
        self.assertEqual(turn.text, "")

    def test_images_without_text_start_a_turn(self):
        pic = Image("a.png", "image/png", b"1")
        turn = self.turns.begin("me", "", [pic])
        assert turn is not None
        self.assertEqual(turn.images, [pic])
        self.assertEqual(turn.text, "")

    def test_no_text_and_no_images_is_no_turn(self):
        self.assertIsNone(self.turns.begin("me", "  ", []))

    def test_a_delivered_turn_is_not_folded_in(self):
        first = self.turns.begin("me", "hi")
        assert first is not None
        first.control.commit()
        self.turns.end("me", first)
        second = self.turns.begin("me", "next question")
        assert second is not None
        self.assertEqual(second.text, "next question")

    def test_committed_turns_cannot_be_cancelled(self):
        first = self.turns.begin("me", "hi")
        assert first is not None
        first.control.commit()
        second = self.turns.begin("me", "follow-up")
        assert second is not None
        self.assertFalse(first.control.cancelled)
        self.assertEqual(second.text, "follow-up")

    def test_people_do_not_interrupt_each_other(self):
        first = self.turns.begin("ann", "hi")
        self.turns.begin("bob", "hello")
        assert first is not None
        self.assertFalse(first.control.cancelled)

    def test_cutting_in_cancels_once_and_an_empty_follow_up_restarts_it(self):
        first = self.turns.begin("me", "tell me a story")
        assert first is not None
        self.assertIs(self.turns.interrupt("me"), first)
        self.assertIsNone(self.turns.interrupt("me"))  # still talking: act once
        self.turns.end("me", first)  # the cancelled turn stays to be folded in
        again = self.turns.begin("me", "")  # it was only a cough
        assert again is not None
        self.assertEqual(again.text, "tell me a story")

    def test_interruptions_are_logged(self):
        self.turns.begin("me", "weather in Jakarta?")
        with self.assertLogs("kaltsit.brain.interrupts", level="INFO") as logs:
            self.turns.begin("me", "and Bandung too")
        self.assertIn("test: follow-up from me; dropping the reply in progress", logs.output[0])
        self.assertIn("test: answering me's dropped turn and follow-up together", logs.output[1])
        self.turns.begin("ann", "tell me a story")
        with self.assertLogs("kaltsit.brain.interrupts", level="INFO") as logs:
            self.turns.interrupt("ann")
        self.assertIn("test: ann cut in; dropping the reply in progress", logs.output[0])

    def test_empty_input_never_cancels_a_running_turn(self):
        first = self.turns.begin("me", "hi")
        self.assertIsNone(self.turns.begin("me", "   "))
        assert first is not None
        self.assertFalse(first.control.cancelled)


class StepBrain:
    """Answers once; calls ``during`` inside the model call (a follow-up arriving)."""

    name = "fake"
    supports_tools = False

    def __init__(self, during=None):
        self.during = during

    def generate(self, messages):
        if self.during:
            self.during()
        return "the reply"


class TestAgentCheckpoints(unittest.TestCase):
    def setUp(self):
        self.store = TurnStore(Path(tempfile.mkdtemp()) / "memory.jsonl")

    def agent(self, brain):
        return KaltsitAgent(brain, store=self.store)

    def test_a_turn_cancelled_while_thinking_records_nothing(self):
        control = TurnControl()
        with self.assertRaises(TurnInterrupted):
            self.agent(StepBrain(during=control.cancel)).respond("hi", control=control)
        self.assertEqual(self.store.tail(max_turns=5), [])

    def test_a_turn_cancelled_while_being_delivered_records_nothing(self):
        control = TurnControl()
        spoken = []

        def deliver(reply):
            spoken.append(reply)
            control.cancel()  # cut off mid-sentence

        with self.assertRaises(TurnInterrupted):
            self.agent(StepBrain()).respond("hi", control=control, deliver=deliver)
        self.assertEqual(spoken, ["the reply"])
        self.assertEqual(self.store.tail(max_turns=5), [])

    def test_a_delivered_turn_is_recorded(self):
        control = TurnControl()
        self.agent(StepBrain()).respond("hi", control=control, deliver=lambda reply: None)
        self.assertTrue(control.committed)
        self.assertEqual(self.store.tail(max_turns=5), [("hi", "the reply")])

    def test_a_failed_turn_still_records_what_the_user_said(self):
        class Broken(StepBrain):
            def generate(self, messages):
                raise ProviderError("down")

        with self.assertRaises(ProviderError):
            self.agent(Broken()).respond("hello?")
        self.assertIn("hello?", self.store.path.read_text())


if __name__ == "__main__":
    unittest.main()
