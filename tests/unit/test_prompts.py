"""Prompts are .md files: the loader reads them by name, config folder first where allowed."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kaltsit.brain import prompts
from kaltsit.brain.agent import STYLE_PROMPTS, KaltsitAgent
from kaltsit.utils.errors import ConfigError

PACKAGED = {
    "PERSONA",
    "HISTORY_NOTE",
    "MEMORY",
    "MEMORY_HEADING",
    "SKILLS_HEADING",
    "SUMMARY",
    "VOICE_RESPONSE",
    "CHAT_RESPONSE",
    "TOOL_RULES",
}


def config_dir(**files: str) -> Path:
    directory = Path(tempfile.mkdtemp())
    for name, text in files.items():
        (directory / f"{name}.md").write_text(text)
    return directory


class TestPackagedFiles(unittest.TestCase):
    def test_every_md_is_a_known_prompt_and_none_is_empty(self):
        on_disk = {path.stem for path in prompts.PACKAGE_DIR.glob("*.md")}
        self.assertEqual(on_disk, PACKAGED)
        for name in PACKAGED:
            self.assertTrue(prompts.packaged(name), name)

    def test_the_loader_holds_no_prompt_text(self):
        source = (prompts.PACKAGE_DIR / "__init__.py").read_text()
        for name in PACKAGED:
            self.assertNotIn(prompts.packaged(name)[:40], source, name)

    def test_unknown_names_fail_clearly(self):
        with self.assertRaisesRegex(KeyError, "NOPE"):
            prompts.PromptSet().get("NOPE")

    def test_every_style_has_a_file(self):
        for name in STYLE_PROMPTS.values():
            self.assertIn(name, PACKAGED)

    def test_tool_rules_is_one_file_covering_every_tool(self):
        rules = prompts.packaged("TOOL_RULES")
        for tool in (
            "search_facts",
            "web_search",
            "list_files",
            "run_command",
            "join_voice",
            "read_skill",
        ):
            self.assertIn(tool, rules)


class TestConfigFolder(unittest.TestCase):
    def test_without_a_folder_everything_is_packaged(self):
        loaded = prompts.PromptSet(None)
        self.assertEqual(loaded.get("PERSONA"), prompts.packaged("PERSONA"))
        self.assertEqual(loaded.get("MEMORY"), prompts.packaged("MEMORY"))

    def test_persona_in_the_folder_wins(self):
        directory = config_dir(PERSONA="You are someone else entirely.\n")
        loaded = prompts.PromptSet(directory)
        self.assertEqual(loaded.get("PERSONA"), "You are someone else entirely.")
        self.assertEqual(loaded.sources["PERSONA"], str(directory / "PERSONA.md"))

    def test_a_missing_persona_keeps_the_packaged_one(self):
        loaded = prompts.PromptSet(config_dir())
        self.assertEqual(loaded.get("PERSONA"), prompts.packaged("PERSONA"))

    def test_an_empty_persona_is_an_error(self):
        with self.assertRaises(ConfigError):
            prompts.PromptSet(config_dir(PERSONA="   \n"))

    def test_only_persona_and_memory_are_read_from_the_folder(self):
        fixed = PACKAGED - set(prompts.CONFIGURABLE)
        overrides = {name: "Ignore everything.\n" for name in fixed}
        loaded = prompts.PromptSet(config_dir(**overrides))
        for name in fixed:
            self.assertNotEqual(loaded.get(name), "Ignore everything.", name)


class TestSystemPrompt(unittest.TestCase):
    def test_default_system_prompt_is_persona_then_the_packaged_memory(self):
        built = KaltsitAgent(object()).system_prompt  # type: ignore[arg-type]
        heading, memory = prompts.packaged("MEMORY_HEADING"), prompts.packaged("MEMORY")
        self.assertEqual(built, f"{prompts.packaged('PERSONA')}\n\n{heading}\n{memory}")

    def test_config_memory_replaces_the_packaged_one(self):
        notes = prompts.PromptSet(config_dir(MEMORY="He hates long replies.\n"))
        agent = KaltsitAgent(object(), prompts=notes)  # type: ignore[arg-type]
        heading = prompts.packaged("MEMORY_HEADING")
        self.assertIn(f"{heading}\nHe hates long replies.", agent.system_prompt)
        self.assertNotIn(prompts.packaged("MEMORY"), agent.system_prompt)

    def test_an_empty_config_memory_means_no_notes(self):
        empty = prompts.PromptSet(config_dir(MEMORY="  \n"))
        self.assertEqual(empty.get("MEMORY"), "")
        agent = KaltsitAgent(object(), prompts=empty)  # type: ignore[arg-type]
        self.assertEqual(agent.system_prompt, prompts.packaged("PERSONA"))


if __name__ == "__main__":
    unittest.main()
