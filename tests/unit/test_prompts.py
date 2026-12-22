"""Every brain prompt lives in one module and nothing duplicates the text."""

from __future__ import annotations

import unittest

from kaltsit.brain import compact, persona, prompts, providers, toolbox


class TestPromptRegistry(unittest.TestCase):
    def test_every_prompt_is_present_and_non_empty(self):
        expected = {
            "persona",
            "memory_note",
            "tool_rules",
            "tool_force",
            "summary",
            "fallback_system",
            "voice_style",
            "chat_style",
            "web_rules",
            "call_rules",
        }
        self.assertEqual(set(prompts.PROMPTS), expected)
        for name, text in prompts.PROMPTS.items():
            self.assertTrue(text.strip(), name)

    def test_get_returns_and_rejects(self):
        self.assertEqual(prompts.get("persona"), prompts.PERSONA)
        with self.assertRaises(KeyError):
            prompts.get("nope")

    def test_modules_share_the_same_strings(self):
        self.assertEqual(toolbox.INSTRUCTIONS, prompts.TOOL_RULES)
        self.assertEqual(toolbox.ALWAYS_HINT, prompts.TOOL_FORCE)
        self.assertEqual(compact.PROMPT, prompts.SUMMARY)
        self.assertEqual(providers._FALLBACK_SYSTEM, prompts.FALLBACK_SYSTEM)

    def test_prompt_set_falls_back_to_builtins_without_a_directory(self):
        loaded = prompts.PromptSet(None)
        self.assertEqual(loaded.get("persona"), prompts.PERSONA)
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
        built = persona.build_system_prompt()
        self.assertTrue(built.startswith(prompts.PERSONA))
        self.assertIn(prompts.MEMORY_NOTE, built)


if __name__ == "__main__":
    unittest.main()
