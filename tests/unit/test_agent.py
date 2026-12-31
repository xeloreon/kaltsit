"""Agent behaviour: prompt shape, history flow, empty-response handling."""

from __future__ import annotations

import fcntl
import tempfile
import threading
import time
import unittest
from pathlib import Path

from kaltsit.brain import prompts
from kaltsit.brain.agent import KaltsitAgent
from kaltsit.brain.documents import Document
from kaltsit.brain.images import DEFAULT_PROMPT, Image
from kaltsit.brain.memory import ConversationMemory
from kaltsit.brain.store import TurnStore
from kaltsit.utils.errors import ProviderError


class FakeStore(TurnStore):
    """A real store on a throwaway path that also remembers what it was given."""

    def __init__(self):
        super().__init__(Path(tempfile.mkdtemp()) / "memory.jsonl")
        self.lines: list[tuple[str, str]] = []

    def append(self, role, text):
        self.lines.append((role, text))


class FakeBrain:
    name = "fake"

    def __init__(self, replies=None):
        self.replies = list(replies or ["fine."])
        self.calls: list[list[dict]] = []

    def generate(self, messages):
        self.calls.append([dict(m) for m in messages])
        return self.replies.pop(0) if self.replies else ""


class TestTurnLog(unittest.TestCase):
    def test_both_sides_of_a_turn_are_recorded(self):
        store = FakeStore()
        agent = KaltsitAgent(FakeBrain(["reply"]), store=store)
        agent.respond("question")
        self.assertEqual(store.lines, [("user", "question"), ("assistant", "reply")])

    def test_failed_generation_still_records_the_user_turn(self):
        store = FakeStore()

        class Exploding(FakeBrain):
            def generate(self, messages):
                raise ProviderError("boom")

        with self.assertRaises(ProviderError):
            KaltsitAgent(Exploding(), store=store).respond("question")
        self.assertEqual(store.lines, [("user", "question")])

    def test_empty_input_records_nothing(self):
        store = FakeStore()
        with self.assertRaises(ProviderError):
            KaltsitAgent(FakeBrain(), store=store).respond("   ")
        self.assertEqual(store.lines, [])

    def test_agent_without_store_still_works(self):
        self.assertEqual(KaltsitAgent(FakeBrain(["ok"])).respond("q"), "ok")


class ImageBrain(FakeBrain):
    supports_images = True


class TestImages(unittest.TestCase):
    def image(self):
        return Image("cat.png", "image/png", b"png")

    def test_the_turn_carries_image_parts_and_history_keeps_a_placeholder(self):
        store = FakeStore()
        brain = ImageBrain()
        KaltsitAgent(brain, store=store).respond("what is this?", images=[self.image()])
        sent = brain.calls[-1][-1]
        self.assertEqual(sent["role"], "user")
        self.assertEqual(sent["content"][0], {"type": "text", "text": "what is this?"})
        self.assertEqual(sent["content"][1]["type"], "image_url")
        self.assertEqual(store.lines[0], ("user", "what is this?\n[image: cat.png]"))

    def test_later_turns_see_the_placeholder_not_the_picture(self):
        brain = ImageBrain(["first", "second"])
        agent = KaltsitAgent(brain)
        agent.respond("look", images=[self.image()])
        agent.respond("and now?")
        users = [m for m in brain.calls[-1] if m["role"] == "user"]
        self.assertEqual(users[0]["content"], "look\n[image: cat.png]")
        self.assertEqual(users[1]["content"], "and now?")

    def test_an_image_without_text_gets_a_default_prompt(self):
        brain = ImageBrain()
        KaltsitAgent(brain).respond("", images=[self.image()])
        self.assertEqual(brain.calls[-1][-1]["content"][0]["text"], DEFAULT_PROMPT)

    def test_an_engine_without_image_support_is_refused(self):
        brain = FakeBrain()
        brain.supports_tools = True
        with self.assertRaises(ProviderError):
            KaltsitAgent(brain).respond("what?", images=[self.image()])


class TestDocuments(unittest.TestCase):
    def doc(self):
        return Document("report.pdf", "--- page 1 ---\nhello")

    def test_the_turn_text_carries_the_pdf_text_and_history_the_placeholder(self):
        store = FakeStore()
        brain = FakeBrain(["got it"])
        KaltsitAgent(brain, store=store).respond("summarize", documents=[self.doc()])
        sent = brain.calls[-1][-1]
        self.assertEqual(sent["role"], "user")
        self.assertIsInstance(sent["content"], str)
        self.assertIn("summarize", sent["content"])
        self.assertIn("[PDF: report.pdf]", sent["content"])
        self.assertIn("hello", sent["content"])
        self.assertEqual(store.lines[0], ("user", "summarize\n[pdf: report.pdf]"))

    def test_a_pdf_works_on_an_engine_without_image_support(self):
        brain = FakeBrain(["ok"])
        self.assertEqual(KaltsitAgent(brain).respond("summarize", documents=[self.doc()]), "ok")

    def test_a_pdf_alone_needs_no_text(self):
        brain = FakeBrain(["ok"])
        KaltsitAgent(brain).respond("", documents=[self.doc()])
        self.assertIn("[PDF: report.pdf]", brain.calls[-1][-1]["content"])

    def test_an_image_and_a_pdf_together(self):
        class ImageBrain(FakeBrain):
            supports_images = True

        brain = ImageBrain(["ok"])
        KaltsitAgent(brain).respond(
            "what?", images=[Image("cat.png", "image/png", b"png")], documents=[self.doc()]
        )
        parts = brain.calls[-1][-1]["content"]
        self.assertEqual(parts[0]["type"], "text")
        self.assertIn("[PDF: report.pdf]", parts[0]["text"])
        self.assertEqual(parts[1]["type"], "image_url")


class SlowBrain:
    """Notes how many generate() calls overlap."""

    name = "slow"

    def __init__(self):
        self.active = 0
        self.most = 0
        self.guard = threading.Lock()

    def generate(self, messages):
        with self.guard:
            self.active += 1
            self.most = max(self.most, self.active)
        time.sleep(0.02)
        with self.guard:
            self.active -= 1
        return "ok"


class TestConcurrentTurns(unittest.TestCase):
    def test_turns_from_several_front_ends_never_overlap(self):
        store, brain = FakeStore(), SlowBrain()
        agent = KaltsitAgent(brain, store=store)
        threads = [threading.Thread(target=agent.respond, args=(f"q{i}",)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(brain.most, 1)
        roles = [role for role, _ in store.lines]
        self.assertEqual(roles, ["user", "assistant"] * 4)  # pairs stay together


class TestAgent(unittest.TestCase):
    def test_system_prompt_is_first_and_user_is_last(self):
        brain = FakeBrain()
        agent = KaltsitAgent(brain, ConversationMemory())
        agent.respond("hello")
        messages = brain.calls[0]
        self.assertEqual(messages[0]["role"], "system")
        # The persona text is editable, so assert it *is* the persona, not its wording.
        self.assertTrue(messages[0]["content"].startswith(prompts.packaged("PERSONA")))
        self.assertEqual(messages[-1], {"role": "user", "content": "hello"})

    def test_voice_turns_get_the_spoken_style_prompt(self):
        brain = FakeBrain(["ok"])
        agent = KaltsitAgent(brain)
        agent.respond("hi", source="voice")
        system = brain.calls[0][0]["content"]
        self.assertIn(prompts.packaged("VOICE_RESPONSE"), system)
        self.assertNotIn(prompts.packaged("CHAT_RESPONSE"), system)

    def test_chat_is_the_default_and_unknown_sources_are_rejected(self):
        brain = FakeBrain(["ok"])
        agent = KaltsitAgent(brain)
        agent.respond("hi")
        self.assertIn(prompts.packaged("CHAT_RESPONSE"), brain.calls[0][0]["content"])
        self.assertNotIn(prompts.packaged("VOICE_RESPONSE"), brain.calls[0][0]["content"])
        with self.assertRaises(ProviderError):
            agent.respond("hi", source="phone")

    def test_history_is_sent_as_turns(self):
        brain = FakeBrain(["first reply", "second reply"])
        agent = KaltsitAgent(brain, ConversationMemory(max_turns=5))
        agent.respond("q1")
        agent.respond("q2")

        second = brain.calls[1]
        self.assertEqual(
            [(m["role"], m["content"]) for m in second[1:]],
            [
                ("user", "q1"),
                ("assistant", "first reply"),
                (
                    "system",
                    prompts.packaged("HISTORY_NOTE"),
                ),  # right after the history it describes
                ("user", "q2"),
            ],
        )

    def test_input_is_stripped(self):
        brain = FakeBrain()
        agent = KaltsitAgent(brain)
        agent.respond("  hi  ")
        self.assertEqual(brain.calls[0][-1]["content"], "hi")

    def test_empty_input_rejected_without_calling_brain(self):
        brain = FakeBrain()
        agent = KaltsitAgent(brain)
        with self.assertRaises(ProviderError):
            agent.respond("   ")
        self.assertEqual(brain.calls, [])

    def test_empty_reply_raises_and_does_not_pollute_history(self):
        brain = FakeBrain([""])
        agent = KaltsitAgent(brain)
        with self.assertRaises(ProviderError):
            agent.respond("hello")
        self.assertEqual(len(agent.memory), 0)

    def test_none_reply_raises(self):
        class NoneBrain:
            name = "none"

            def generate(self, messages):
                return None

        agent = KaltsitAgent(NoneBrain())
        with self.assertRaises(ProviderError):
            agent.respond("hello")


class TestSeveralProcesses(unittest.TestCase):
    """The console and a background gateway are two agents on one turn file."""

    def setUp(self):
        self.path = Path(tempfile.mkdtemp()) / "memory.jsonl"

    def test_a_turn_sees_what_the_other_process_said(self):
        console = KaltsitAgent(FakeBrain(["hi from the console"]), store=TurnStore(self.path))
        gateway_brain = FakeBrain(["hi from discord"])
        gateway = KaltsitAgent(gateway_brain, store=TurnStore(self.path))
        console.respond("typed in the terminal")
        gateway.respond("said on discord")
        sent = [m["content"] for m in gateway_brain.calls[0]]
        self.assertIn("typed in the terminal", sent)
        self.assertIn("hi from the console", sent)

    def test_a_turn_waits_while_another_process_holds_the_lock(self):
        agent = KaltsitAgent(FakeBrain(["done"]), store=TurnStore(self.path))
        done = threading.Event()
        with open(self.path.parent / "turn.lock", "w") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            worker = threading.Thread(target=lambda: (agent.respond("hello"), done.set()))
            worker.start()
            self.assertFalse(done.wait(0.3), "turn ran while the lock was held")
        self.assertTrue(done.wait(5), "turn never ran after the lock was released")
        worker.join()


if __name__ == "__main__":
    unittest.main()
