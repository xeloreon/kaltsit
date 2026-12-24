"""Web search/fetch as tools: schemas, dispatch, prompt wiring."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kaltsit.brain.agent import KaltsitAgent
from kaltsit.brain.knowledge import FactStore
from kaltsit.brain.prompts import packaged
from kaltsit.brain.toolbox import FETCH_CHARS, SCHEMAS, WEB_SCHEMAS, Toolbox
from kaltsit.brain.topics import TopicStore
from kaltsit.config import Config


class FakeWeb:
    def __init__(self):
        self.searches: list[str] = []
        self.fetches: list[tuple[str, str | None]] = []

    def search(self, query, max_results=5):
        self.searches.append(query)
        return [
            {"title": "Kafka docs", "url": "https://kafka.apache.org", "snippet": "consumers"},
            {
                "title": "Release notes",
                "url": "https://kafka.apache.org/releases",
                "snippet": "3.9",
            },
        ]

    def fetch(self, url, prompt=None):
        self.fetches.append((url, prompt))
        return "x" * (FETCH_CHARS + 500)


class ToolCapable:
    name = "fake"
    supports_tools = True


class Base(unittest.TestCase):
    def setUp(self):
        db = Path(tempfile.mkdtemp()) / "memory.db"
        self.web = FakeWeb()
        self.box = Toolbox(TopicStore(db), FactStore(db), self.web)
        self.box_no_web = Toolbox(TopicStore(db), FactStore(db))


class TestSchemas(Base):
    def test_web_tools_only_when_a_client_is_wired(self):
        names = [s["function"]["name"] for s in self.box.schemas()]
        self.assertEqual(names, [s["function"]["name"] for s in SCHEMAS + WEB_SCHEMAS])
        other = [s["function"]["name"] for s in self.box_no_web.schemas()]
        self.assertEqual(other, [s["function"]["name"] for s in SCHEMAS])


class TestDispatch(Base):
    def test_web_search_formats_hits_and_echoes_the_query(self):
        out = self.box.call("web_search", json.dumps({"query": "kafka consumer group"}))
        self.assertEqual(self.web.searches, ["kafka consumer group"])
        self.assertIn("Kafka docs", out)
        self.assertIn("https://kafka.apache.org", out)
        self.assertIn("consumers", out)

    def test_web_search_needs_a_query(self):
        self.assertIn("error", self.box.call("web_search", '{"query": "  "}'))

    def test_web_fetch_passes_the_prompt_and_truncates(self):
        out = self.box.call(
            "web_fetch", json.dumps({"url": "https://kafka.apache.org", "prompt": "what changed"})
        )
        self.assertEqual(self.web.fetches, [("https://kafka.apache.org", "what changed")])
        self.assertEqual(len(out), FETCH_CHARS + len("\n…[truncated]"))

    def test_web_fetch_needs_a_url(self):
        self.assertIn("error", self.box.call("web_fetch", "{}"))

    def test_web_tools_are_unknown_without_a_client(self):
        self.assertIn("unknown tool", self.box_no_web.call("web_search", '{"query": "x"}'))


class TestAgentWiring(unittest.TestCase):
    def setUp(self):
        db = Path(tempfile.mkdtemp()) / "memory.db"
        self.web = FakeWeb()
        self.agent = KaltsitAgent(
            brain=ToolCapable(),  # _system_for does not call the brain
            store=None,
            topics=TopicStore(db),
            facts=FactStore(db),
            toolbox=Toolbox(TopicStore(db), FactStore(db), self.web),
        )
        self.plain = KaltsitAgent(
            brain=ToolCapable(),
            store=None,
            topics=TopicStore(db),
            facts=FactStore(db),
            toolbox=Toolbox(TopicStore(db), FactStore(db)),
        )

    def test_the_whole_tool_rules_file_goes_in_every_turn(self):
        rules = packaged("TOOL_RULES")
        self.assertIn(rules, self.agent._system_for("hello"))
        self.assertIn(rules, self.plain._system_for("hello"))

    def test_web_search_has_no_switch(self):
        config = Config.from_env({"WEB_SEARCH": "false"}, load_env_file=False)
        self.assertFalse(hasattr(config.web, "enabled"))


if __name__ == "__main__":
    unittest.main()
