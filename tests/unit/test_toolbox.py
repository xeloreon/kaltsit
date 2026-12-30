"""The memory tool surface and the agent's tool loop."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kaltsit.api.types import Completion, ToolCall
from kaltsit.brain import prompts
from kaltsit.brain.agent import KaltsitAgent
from kaltsit.brain.knowledge import FactStore
from kaltsit.brain.store import TurnStore
from kaltsit.brain.toolbox import SCHEMAS, Toolbox
from kaltsit.brain.topics import TopicStore
from kaltsit.utils.errors import ProviderError


class ToolBrain:
    """Returns queued completions; records the tools it was offered."""

    name = "fake"
    supports_tools = True

    def __init__(self, results):
        self.results = list(results)
        self.offered: list[object] = []
        self.messages: list[list[dict]] = []

    def generate(self, messages):
        return self.complete(messages).text

    def complete(self, messages, *, tools=None):
        self.offered.append(tools)
        self.messages.append([dict(m) for m in messages])
        return self.results.pop(0) if self.results else Completion(text="done")


def call(name, **arguments):
    return ToolCall(id=f"call_{name}", name=name, arguments=json.dumps(arguments))


class Stores(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        db = self.dir / "memory.db"
        self.topics, self.facts = TopicStore(db), FactStore(db)
        self.box = Toolbox(self.topics, self.facts)


class TestToolSurface(Stores):
    def test_readers_and_writers_are_separate_tools(self):
        names = [schema["function"]["name"] for schema in SCHEMAS]
        self.assertEqual(
            names,
            [
                "search_facts",
                "read_fact",
                "search_topics",
                "read_topic",
                "save_fact",
                "save_topic",
            ],
        )

    def test_memory_schemas_by_default(self):
        self.assertEqual(self.box.schemas(), SCHEMAS)

    def test_search_facts_returns_only_facts(self):
        self.facts.remember("llm_model", "deepseek-v4.1-flash")
        self.topics.add("Kafka migration", "moving consumers")
        out = self.box.call("search_facts", '{"query": "kafka model"}')
        self.assertIn("llm_model", out)
        self.assertNotIn("Kafka migration", out)

    def test_search_topics_returns_only_topics(self):
        self.facts.remember("llm_model", "deepseek-v4.1-flash")
        self.topics.add("Kafka migration", "moving consumers")
        out = self.box.call("search_topics", '{"query": "kafka model"}')
        self.assertIn("Kafka migration", out)
        self.assertNotIn("llm_model", out)

    def test_empty_searches_say_so(self):
        self.assertEqual(self.box.call("search_facts", '{"query": "zzz"}'), "no facts matched")
        self.assertEqual(self.box.call("search_topics", '{"query": "zzz"}'), "no topics matched")

    def test_read_fact_shows_current_and_earlier_values(self):
        self.facts.remember("llm_model", "deepseek")
        self.facts.remember("llm_model", "claude")
        out = self.box.call("read_fact", '{"subject": "llm_model"}')
        self.assertIn("llm_model: claude", out)
        self.assertIn("earlier: deepseek", out)
        self.assertIn("no fact stored", self.box.call("read_fact", '{"subject": "nope"}'))

    def test_read_topic_by_id(self):
        topic_id = self.topics.add("Kafka migration", "moving consumers")
        self.assertIn("moving consumers", self.box.call("read_topic", f'{{"id": {topic_id}}}'))
        self.assertIn("no topic", self.box.call("read_topic", '{"id": 999}'))

    def test_save_fact_adds_then_updates(self):
        self.box.call("save_fact", '{"subject": "llm_model", "content": "deepseek"}')
        self.box.call("save_fact", '{"subject": "llm_model", "content": "claude"}')
        self.assertEqual(self.facts.count(), 2)
        self.assertEqual([h["content"] for h in self.facts.search("model")], ["claude"])

    def test_save_topic_creates_then_rewrites(self):
        created = self.box.call("save_topic", '{"title": "Kafka", "summary": "first pass"}')
        topic_id = int(created.split()[-1])
        self.box.call(
            "save_topic", f'{{"id": {topic_id}, "title": "Kafka", "summary": "final plan"}}'
        )
        stored = self.topics.get(topic_id)
        assert stored is not None
        self.assertEqual(stored["summary"], "final plan")
        unknown = self.box.call("save_topic", '{"id": 99, "title": "x", "summary": "y"}')
        self.assertIn("no topic", unknown)

    def test_writers_need_their_fields(self):
        self.assertIn("error", self.box.call("save_fact", '{"subject": "x"}'))
        self.assertIn("error", self.box.call("save_topic", '{"title": "x"}'))

    def test_bad_arguments_do_not_raise(self):
        self.assertIn("error", self.box.call("search_facts", "not json"))
        self.assertIn("error", self.box.call("nope", "{}"))

    def test_log_names_the_source_of_each_call(self):
        with self.assertLogs("kaltsit.brain.toolbox", level="INFO") as logs:
            self.box.call("search_facts", '{"query": "kafka"}')
            self.box.call("search_topics", '{"query": "kafka"}', source="code")
        output = "\n".join(logs.output)
        self.assertIn("tool search_facts source=model", output)
        self.assertIn("tool search_topics source=code", output)


class FakeCall:
    def __init__(self):
        self.calls: list[str] = []

    def join(self):
        self.calls.append("join")
        return "joined lounge"

    def leave(self):
        self.calls.append("leave")
        return "left lounge"

    def deafen(self, on):
        self.calls.append(f"deafen {on}")
        return "deafened" if on else "undeafened"

    def mute(self, on):
        self.calls.append(f"mute {on}")
        return "muted" if on else "unmuted"

    def status(self):
        self.calls.append("status")
        return "Voice: not in a voice channel"


class TestCallTools(Stores):
    @staticmethod
    def names(schemas):
        return {s["function"]["name"] for s in schemas}

    def test_call_tools_only_when_a_call_is_attached(self):
        self.assertNotIn("join_voice", self.names(self.box.schemas()))
        self.box.call_control = FakeCall()
        self.assertLessEqual(
            {"join_voice", "leave_voice", "deafen_self", "mute_self", "voice_status"},
            self.names(self.box.schemas()),
        )

    def test_without_a_call_the_tools_are_unknown(self):
        self.assertIn("unknown tool", self.box.call("join_voice", "{}"))

    def test_tools_drive_the_controller(self):
        fake = FakeCall()
        self.box.call_control = fake
        self.assertEqual(self.box.call("join_voice", "{}"), "joined lounge")
        self.assertEqual(self.box.call("leave_voice", ""), "left lounge")
        self.assertEqual(fake.calls, ["join", "leave"])

    def test_deafen_reads_on_as_a_flag(self):
        fake = FakeCall()
        self.box.call_control = fake
        self.assertEqual(self.box.call("deafen_self", '{"on": true}'), "deafened")
        self.assertEqual(self.box.call("deafen_self", '{"on": false}'), "undeafened")
        self.assertEqual(self.box.call("deafen_self", '{"on": "false"}'), "undeafened")
        self.assertEqual(fake.calls, ["deafen True", "deafen False", "deafen False"])

    def test_mute_reads_on_as_a_flag(self):
        fake = FakeCall()
        self.box.call_control = fake
        self.assertEqual(self.box.call("mute_self", '{"on": true}'), "muted")
        self.assertEqual(self.box.call("mute_self", '{"on": "false"}'), "unmuted")
        self.assertEqual(fake.calls, ["mute True", "mute False"])

    def test_voice_status_asks_the_controller(self):
        fake = FakeCall()
        self.box.call_control = fake
        self.assertIn("not in a voice channel", self.box.call("voice_status", ""))
        self.assertEqual(fake.calls, ["status"])


class FakeClock:
    def __init__(self):
        self.calls: list[str] = []

    def at(self, timezone_name=""):
        self.calls.append(timezone_name)
        return "Sunday, 27 December 2026 09:30 Asia/Jakarta (UTC+07:00)"


class TestTimeTool(TestCallTools):
    def test_current_time_only_when_a_clock_is_attached(self):
        self.assertNotIn("current_time", self.names(self.box.schemas()))
        self.box.clock = clock = FakeClock()
        self.assertIn("current_time", self.names(self.box.schemas()))
        self.assertIn("09:30", self.box.call("current_time", '{"timezone": "Asia/Jakarta"}'))
        self.assertEqual(clock.calls, ["Asia/Jakarta"])
        self.box.call("current_time", "{}")
        self.assertEqual(clock.calls[-1], "")


class FakeShell:
    def __init__(self):
        self.commands: list[str] = []

    def run(self, command):
        self.commands.append(command)
        return "exit 0"


class TestShellTool(TestCallTools):
    def test_run_command_only_when_a_shell_is_attached(self):
        self.assertNotIn("run_command", self.names(self.box.schemas()))
        self.assertIn("unknown tool", self.box.call("run_command", '{"command": "ls"}'))
        self.box.shell = FakeShell()
        self.assertIn("run_command", self.names(self.box.schemas()))

    def test_run_command_hands_the_command_to_the_shell(self):
        self.box.shell = fake = FakeShell()
        self.assertEqual(self.box.call("run_command", '{"command": "ls ~"}'), "exit 0")
        self.assertEqual(fake.commands, ["ls ~"])


class FakeFiles:
    def __init__(self):
        self.calls: list[tuple] = []

    def list(self, path):
        self.calls.append(("list", path))
        return "listing"

    def read(self, path, start_line):
        self.calls.append(("read", path, start_line))
        return "text"

    def search(self, query, path):
        self.calls.append(("search", query, path))
        return "hits"


class TestFileTools(TestCallTools):
    def test_file_tools_only_when_a_reader_is_attached(self):
        self.assertNotIn("read_file", self.names(self.box.schemas()))
        self.box.files = FakeFiles()
        names = self.names(self.box.schemas())
        self.assertLessEqual({"list_files", "read_file", "search_files"}, names)

    def test_file_tools_pass_their_arguments(self):
        self.box.files = fake = FakeFiles()
        self.box.call("list_files", "{}")
        self.box.call("read_file", '{"path": "a.md", "start_line": "40"}')
        self.box.call("search_files", '{"query": "voice", "path": "notes"}')
        self.assertEqual(
            fake.calls, [("list", ""), ("read", "a.md", 40), ("search", "voice", "notes")]
        )
        self.assertIn("integer", self.box.call("read_file", '{"path": "a", "start_line": "x"}'))


class TestToolLoop(Stores):
    def agent(self, brain, max_calls=3):
        return KaltsitAgent(
            brain,
            store=TurnStore(self.dir / "memory.jsonl"),
            topics=self.topics,
            facts=self.facts,
            toolbox=self.box,
            max_tool_calls=max_calls,
        )

    def test_tool_call_is_executed_then_answered(self):
        self.facts.remember("kaltsit_tts", "ElevenLabs voice qk4C")
        brain = ToolBrain(
            [
                Completion(text="", tool_calls=[call("search_facts", query="tts voice")]),
                Completion(text="You use ElevenLabs."),
            ]
        )
        self.assertEqual(self.agent(brain).respond("which voice?"), "You use ElevenLabs.")
        self.assertEqual(brain.offered[0], SCHEMAS)

        follow_up = brain.messages[-1]
        self.assertEqual(follow_up[-2]["role"], "assistant")
        self.assertEqual(follow_up[-1]["role"], "tool")
        self.assertEqual(follow_up[-1]["tool_call_id"], "call_search_facts")
        self.assertIn("ElevenLabs voice qk4C", follow_up[-1]["content"])

    def test_budget_forces_an_answer_instead_of_failing(self):
        brain = ToolBrain(
            [
                Completion(text="", tool_calls=[call("search_facts", query="a")]),
                Completion(text="", tool_calls=[call("search_facts", query="b")]),
                Completion(text="", tool_calls=[call("search_facts", query="c")]),
                Completion(text="answering with what I have"),
            ]
        )
        self.assertEqual(
            self.agent(brain, max_calls=2).respond("loop forever"),
            "answering with what I have",
        )
        self.assertIsNone(brain.offered[-1])

    def test_budget_that_is_ignored_is_an_error(self):
        brain = ToolBrain(
            [Completion(text="", tool_calls=[call("search_facts", query="x")]) for _ in range(4)]
        )
        with self.assertRaises(ProviderError):
            self.agent(brain, max_calls=1).respond("loop forever")

    def test_engine_without_tools_falls_back_to_code_side_recall(self):
        self.facts.remember("llm_model", "deepseek-v4.1-flash")
        brain = ToolBrain([Completion(text="plain answer")])
        brain.supports_tools = False
        agent = self.agent(brain)
        self.assertEqual(agent.respond("which model?"), "plain answer")
        self.assertIsNone(brain.offered[0])
        system = brain.messages[0][0]["content"]
        self.assertIn("deepseek-v4.1-flash", system)
        self.assertNotIn("Memory tools are available", system)

    def test_tools_on_means_no_code_side_injection(self):
        self.facts.remember("llm_model", "deepseek-v4.1-flash")
        self.topics.add("Kafka migration", "moving consumers")
        brain = ToolBrain([Completion(text="ok")])
        with self.assertLogs("kaltsit.brain.agent", level="INFO") as logs:
            prompt = self.agent(brain)._system_for("kafka model")
        self.assertNotIn("Known facts", prompt)
        self.assertNotIn("Earlier topic", prompt)
        self.assertIn("injected=False", "\n".join(logs.output))

    def test_skills_are_indexed_in_the_prompt_and_loaded_by_tool(self):
        from kaltsit.brain.skills import SkillLibrary

        self.box.skills = SkillLibrary(values={"kaltsit": "kaltsit"})
        self.assertIn("read_skill", [s["function"]["name"] for s in self.box.schemas()])
        system = self.agent(ToolBrain([]))._system_for("hi")
        self.assertIn(prompts.packaged("SKILLS_HEADING"), system)
        self.assertIn("- self: Use when the user asks about you yourself", system)
        self.assertNotIn("## Your logs", system)  # the body only comes through read_skill
        self.assertIn("## Your logs", self.box.call("read_skill", '{"name": "self"}'))

    def test_tool_instructions_are_a_separate_block(self):
        brain = ToolBrain([Completion(text="ok")])
        system = self.agent(brain)._system_for("hi")
        self.assertIn("Memory tools are available", system)
        self.assertTrue(system.startswith(prompts.packaged("PERSONA")))


if __name__ == "__main__":
    unittest.main()
