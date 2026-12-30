"""Skills: the loader, and the `self` skill kept in step with the code."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kaltsit.brain import toolbox
from kaltsit.brain.skills import SkillLibrary
from kaltsit.config import SETTINGS
from kaltsit.utils.errors import ConfigError


def write(folder: Path, name: str, text: str) -> None:
    (folder / name).mkdir(parents=True, exist_ok=True)
    (folder / name / "SKILL.md").write_text(text, encoding="utf-8")


class TestLibrary(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        write(
            self.folder,
            "demo",
            "---\nname: demo\ndescription: Use for demos.\n---\nRun {{kaltsit}}.\n",
        )
        (self.folder / "demo" / "references").mkdir()
        (self.folder / "demo" / "references" / "more.md").write_text("deeper\n")
        self.library = SkillLibrary(self.folder, values={"kaltsit": "/usr/bin/kaltsit"})

    def test_the_index_is_name_and_description(self):
        [skill] = self.library.index()
        self.assertEqual((skill.name, skill.description), ("demo", "Use for demos."))

    def test_read_fills_in_runtime_values(self):
        self.assertIn("Run /usr/bin/kaltsit.", self.library.read("demo"))

    def test_read_opens_another_file_in_the_skill(self):
        self.assertEqual(self.library.read("demo", "references/more.md"), "deeper\n")

    def test_unknown_skill_or_file_is_an_error_text(self):
        self.assertIn("available: demo", self.library.read("nope"))
        self.assertIn("files: SKILL.md, references/more.md", self.library.read("demo", "x.md"))

    def test_a_file_outside_the_skill_is_refused(self):
        write(self.folder, "other", "---\nname: other\ndescription: d\n---\nsecret\n")
        out = self.library.read("demo", "../other/SKILL.md")
        self.assertTrue(out.startswith("error:"))
        self.assertNotIn("secret", out)

    def test_a_skill_without_a_proper_header_fails_at_startup(self):
        write(self.folder, "broken", "no header here\n")
        with self.assertRaises(ConfigError):
            SkillLibrary(self.folder)


class TestSelfSkill(unittest.TestCase):
    """She learns about herself from `self`, so it has to follow the code."""

    def setUp(self):
        self.text = SkillLibrary(values={"kaltsit": "kaltsit"}).read("self")

    def test_it_is_packaged(self):
        self.assertIn("self", [skill.name for skill in SkillLibrary().index()])

    def test_every_tool_is_listed(self):
        groups = (
            "SCHEMAS",
            "WEB_SCHEMAS",
            "FILE_SCHEMAS",
            "SHELL_SCHEMAS",
            "SKILL_SCHEMAS",
            "CALL_SCHEMAS",
            "TIME_SCHEMAS",
        )
        for group in groups:
            for schema in getattr(toolbox, group):
                self.assertIn(f"`{schema['function']['name']}`", self.text, group)

    def test_every_setting_is_listed(self):
        for setting in SETTINGS:
            self.assertIn(f"`{setting.env}`", self.text)

    def test_placeholders_are_all_filled(self):
        self.assertNotIn("{{", self.text)


if __name__ == "__main__":
    unittest.main()
