"""Every brain prompt lives in one module and nothing duplicates the text."""

from __future__ import annotations

import unittest

from kaltsit.brain import prompts
from kaltsit.brain.agent import KaltsitAgent


class TestPromptRegistry(unittest.TestCase):
    def test_every_prompt_is_present_and_non_empty(self):
        expected = {
            "persona",
            "memory_note",
            "tool_rules",
            "summary",
            "fallback_system",
            "voice_style",
            "chat_style",
            "web_rules",
            "call_rules",
            "shell_rules",
            "files_rules",
        }
        self.assertEqual(set(prompts.PROMPTS), expected)
        for name, text in prompts.PROMPTS.items():
            self.assertTrue(text.strip(), name)

    def test_prompt_set_falls_back_to_builtins_without_a_directory(self):
        loaded = prompts.PromptSet(None)
        self.assertEqual(loaded.get("persona"), prompts.PERSONA)
        with self.assertRaises(KeyError):
            loaded.get("nope")
        self.assertEqual(set(loaded.sources.values()), {"built-in"})

    def test_prompt_set_prefers_files_over_builtins(self):
        import tempfile
        from pathlib import Path

        directory = Path(tempfile.mkdtemp())
        (directory / "PERSONA.md").write_text("You are someone else entirely.\n")
        loaded = prompts.PromptSet(directory)

        self.assertEqual(loaded.get("persona"), "You are someone else entirely.")
        self.assertEqual(loaded.sources["persona"], str(directory / "PERSONA.md"))
        self.assertEqual(loaded.sources["tool_rules"], "built-in")

    def test_empty_prompt_file_is_an_error(self):
        import tempfile
        from pathlib import Path

        from kaltsit.utils.errors import ConfigError

        directory = Path(tempfile.mkdtemp())
        (directory / "PERSONA.md").write_text("   \n")
        with self.assertRaises(ConfigError):
            prompts.PromptSet(directory)

    def test_missing_file_is_not_an_error(self):
        import tempfile
        from pathlib import Path

        loaded = prompts.PromptSet(Path(tempfile.mkdtemp()))
        self.assertEqual(loaded.get("persona"), prompts.PERSONA)

    def test_every_source_maps_to_a_known_prompt(self):
        self.assertEqual(set(prompts.SOURCE_PROMPTS), {"voice", "chat"})
        for name in prompts.SOURCE_PROMPTS.values():
            self.assertIn(name, prompts.PROMPTS)
            self.assertIn(name, prompts.FILE_NAMES)

    def test_system_prompt_is_built_from_the_persona_prompt(self):
        built = KaltsitAgent(object()).system_prompt  # type: ignore[arg-type]
        self.assertTrue(built.startswith(prompts.PERSONA))
        self.assertIn(prompts.MEMORY_NOTE, built)


if __name__ == "__main__":
    unittest.main()
