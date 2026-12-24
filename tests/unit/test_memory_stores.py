"""Stores under the agent: topics, facts, summarising compaction, retrieval."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kaltsit.api.types import Completion
from kaltsit.brain.agent import KaltsitAgent
from kaltsit.brain.compact import compact, summarize
from kaltsit.brain.knowledge import FactStore
from kaltsit.brain.prompts import packaged
from kaltsit.brain.store import TurnStore
from kaltsit.brain.topics import TopicStore
from kaltsit.utils.errors import ProviderError

SUMMARY = packaged("SUMMARY")


class FakeBrain:
    name = "fake"

    def __init__(self, replies=None):
        self.replies = list(replies or ["ok"])
        self.calls: list[list[dict]] = []

    def generate(self, messages):
        self.calls.append([dict(m) for m in messages])
        return self.replies.pop(0) if self.replies else ""

    def complete(self, messages, *, tools=None):
        return Completion(text=self.generate(messages))


class Temp(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.store = TurnStore(self.dir / "memory.jsonl")
        # Both stores share one file; two FTS5 tables inside it.
        self.db = self.dir / "memory.db"
        self.topics = TopicStore(self.db)
        self.facts = FactStore(self.db)

    def seed(self, count):
        for i in range(count):
            self.store.append("user", f"question {i}")
            self.store.append("assistant", f"answer {i}")


class TestTopicStore(Temp):
    def test_add_and_search(self):
        self.topics.add("Kafka migration", "Moved cx-backend consumers to the new cluster")
        hits = self.topics.search("what about kafka?")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["title"], "Kafka migration")

    def test_punctuation_does_not_break_match(self):
        self.topics.add("Kaltsit memory", "one continuous pool")
        self.assertEqual(len(self.topics.search('memory?! "quoted" (paren)')), 1)

    def test_empty_query_returns_nothing(self):
        self.topics.add("x", "y")
        self.assertEqual(self.topics.search("?!"), [])


class TestFactStore(Temp):
    def test_remember_supersedes_the_previous_value(self):
        first = self.facts.remember("llm_model", "uses DeepSeek")
        second = self.facts.remember("llm_model", "uses Claude")

        self.assertIsNotNone(first)
        self.assertEqual(self.facts.head("llm_model"), second)
        hits = self.facts.search("which model?")
        self.assertEqual([h["content"] for h in hits], ["uses Claude"])

    def test_old_value_is_kept_but_not_returned(self):
        self.facts.remember("editor", "nvim")
        self.facts.remember("editor", "helix")
        self.assertEqual(self.facts.count(), 2)
        self.assertEqual([h["content"] for h in self.facts.search("editor")], ["helix"])


class TestSummarize(unittest.TestCase):
    def test_previous_summary_is_handed_to_the_model(self):
        brain = FakeBrain(["merged paragraph"])
        self.assertEqual(
            summarize(brain, [("q", "a")], prompt=SUMMARY, previous="we discussed kafka"),
            "merged paragraph",
        )
        body = brain.calls[0][1]["content"]
        self.assertIn("Previous summary:\nwe discussed kafka", body)
        self.assertIn("User: q\nAssistant: a", body)

    def test_first_summary_has_no_previous_block(self):
        brain = FakeBrain(["first paragraph"])
        summarize(brain, [("q", "a")], prompt=SUMMARY)
        self.assertNotIn("Previous summary", brain.calls[0][1]["content"])

    def test_provider_error_returns_none(self):
        class Boom(FakeBrain):
            def generate(self, messages):
                raise ProviderError("down")

        self.assertIsNone(summarize(Boom(), [("q", "a")], prompt=SUMMARY))

    def test_empty_reply_returns_none(self):
        self.assertIsNone(summarize(FakeBrain([""]), [("q", "a")], prompt=SUMMARY))


class TestCompaction(Temp):
    def test_old_turns_become_one_summary_and_are_archived(self):
        self.seed(6)
        brain = FakeBrain(["They talked about Kafka consumers."])

        result = compact(brain, self.store, prompt=SUMMARY, keep_turns=2)

        self.assertEqual(result, {"turns": 4, "summary": "They talked about Kafka consumers."})
        self.assertEqual(self.store.summary(), "They talked about Kafka consumers.")
        self.assertEqual(len(self.store.load()), 2)
        archived = (self.dir / "memory-archive.jsonl").read_text().splitlines()
        self.assertEqual(len(archived), 8)  # 4 pairs x 2 lines, no prior summary to archive
        self.assertEqual(self.topics.count(), 0)
        self.assertEqual(self.facts.count(), 0)

    def test_second_compaction_merges_and_archives_the_old_summary(self):
        brain = FakeBrain(["v1", "v2"])
        self.seed(4)
        compact(brain, self.store, prompt=SUMMARY, keep_turns=1)
        self.seed(4)
        compact(brain, self.store, prompt=SUMMARY, keep_turns=2)

        self.assertEqual(self.store.summary(), "v2")
        self.assertIn("Previous summary:\nv1", brain.calls[1][1]["content"])
        archived = (self.dir / "memory-archive.jsonl").read_text()
        self.assertIn('"role": "summary"', archived)
        self.assertIn("v1", archived)
        self.assertNotIn("v2", archived)

    def test_failed_summary_leaves_the_file_alone(self):
        self.seed(6)
        brain = FakeBrain([""])
        self.assertEqual(
            compact(brain, self.store, prompt=SUMMARY, keep_turns=2), {"turns": 0, "summary": None}
        )
        self.assertEqual(len(self.store.load()), 6)
        self.assertFalse((self.dir / "memory-archive.jsonl").exists())

    def test_nothing_to_compact_when_turns_fit(self):
        self.seed(2)
        brain = FakeBrain()
        self.assertEqual(
            compact(brain, self.store, prompt=SUMMARY, keep_turns=4), {"turns": 0, "summary": None}
        )
        self.assertEqual(brain.calls, [])
        self.assertEqual(len(self.store.load()), 2)


class TestAgentMemory(Temp):
    def agent(self, brain, **kwargs):
        return KaltsitAgent(
            brain,
            store=self.store,
            topics=self.topics,
            facts=self.facts,
            **kwargs,
        )

    def test_recalled_facts_and_topics_reach_the_system_prompt(self):
        self.facts.remember("llm_model", "uses deepseek-v4.1-flash")
        self.topics.add("Kafka migration", "moved consumers to the new cluster")
        brain = FakeBrain(["sure"])
        self.agent(brain).respond("how is the kafka thing going with the model?")

        system = brain.calls[0][0]["content"]
        self.assertIn("Known facts", system)
        self.assertIn("deepseek-v4.1-flash", system)
        self.assertIn("Earlier topic — Kafka migration", system)

    def test_prompt_is_persona_only_for_unrelated_text(self):
        brain = FakeBrain(["sure"])
        self.agent(brain).respond("hello there")
        self.assertNotIn("Known facts", brain.calls[0][0]["content"])

    def test_summary_reaches_the_next_prompt(self):
        self.store.replace([("q", "a")], summary="They agreed on the Kafka plan.")
        brain = FakeBrain(["sure"])
        self.agent(brain).respond("where were we?")
        self.assertIn("Earlier in this conversation:\nThey agreed", brain.calls[0][0]["content"])

    def test_compaction_runs_once_the_file_is_large_enough(self):
        self.seed(12)
        brain = FakeBrain(["ok", "the paragraph"])
        agent = self.agent(brain, summary_at_chars=1)
        agent.respond("another")

        self.assertEqual(self.store.summary(), "the paragraph")
        self.assertEqual(len(self.store.load()), 8)  # keep_turns default


if __name__ == "__main__":
    unittest.main()
