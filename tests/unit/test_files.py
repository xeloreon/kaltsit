"""Read-only file tools: stay inside the roots, never show hidden or key files."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kaltsit.brain import files
from kaltsit.brain.files import FileReader


class FilesCase(unittest.TestCase):
    def setUp(self):
        base = Path(tempfile.mkdtemp())
        self.home = base / "home"
        (self.home / "notes").mkdir(parents=True)
        (self.home / "notes" / "plan.md").write_text("# Plan\nship the voice call\n")
        (self.home / "notes" / "todo.txt").write_text("buy milk\nVOICE test\n")
        (self.home / ".ssh").mkdir()
        (self.home / ".ssh" / "id_rsa").write_text("SECRET voice key")
        (self.home / ".env").write_text("TOKEN=voice-secret")
        (self.home / "server.pem").write_text("voice cert")
        (self.home / "blob.bin").write_bytes(b"voice\0\1\2")
        self.outside = base / "outside.txt"
        self.outside.write_text("voice outside")
        self.reader = FileReader([self.home])


class TestAccess(FilesCase):
    def test_relative_paths_start_at_the_first_root(self):
        self.assertEqual(self.reader.resolve("notes/plan.md"), self.home / "notes" / "plan.md")
        self.assertEqual(self.reader.resolve(""), self.home)

    def test_outside_the_roots_is_refused(self):
        for raw in (str(self.outside), "../outside.txt", "/etc/hostname"):
            with self.assertRaisesRegex(ValueError, "outside the readable folders"):
                self.reader.resolve(raw)

    def test_hidden_and_key_files_are_refused(self):
        for raw in (".ssh/id_rsa", ".env", ".ssh", "server.pem"):
            with self.assertRaisesRegex(ValueError, "hidden or a key file"):
                self.reader.resolve(raw)

    def test_a_symlink_cannot_lead_out_or_into_hidden_files(self):
        os.symlink(self.outside, self.home / "escape.txt")
        os.symlink(self.home / ".env", self.home / "env-link")
        with self.assertRaises(ValueError):
            self.reader.read("escape.txt")
        with self.assertRaises(ValueError):
            self.reader.read("env-link")


class TestTools(FilesCase):
    def test_list_hides_hidden_and_key_files(self):
        out = self.reader.list("")
        self.assertIn("notes/", out)
        self.assertIn("blob.bin", out)
        for hidden in (".ssh", ".env", "server.pem"):
            self.assertNotIn(hidden, out)

    def test_read_numbers_lines_and_pages_long_files(self):
        self.assertIn("2|ship the voice call", self.reader.read("notes/plan.md"))
        big = self.home / "big.txt"
        big.write_text("".join(f"line {n}\n" for n in range(1, 3001)))
        first = self.reader.read("big.txt")
        self.assertLess(len(first), files.READ_CHARS + 200)
        cue = first.rsplit("start_line=", 1)[1].rstrip("]")
        self.assertIn(f"{cue}|line {cue}", self.reader.read("big.txt", int(cue)))

    def test_read_refuses_binaries_and_folders(self):
        with self.assertRaisesRegex(ValueError, "binary"):
            self.reader.read("blob.bin")
        with self.assertRaisesRegex(ValueError, "folder"):
            self.reader.read("notes")

    def test_search_matches_text_and_names_but_never_hidden_files(self):
        out = self.reader.search("voice")
        self.assertIn("plan.md:2: ship the voice call", out)
        self.assertIn("todo.txt:2: VOICE test", out)
        for secret in ("id_rsa", ".env", "server.pem", "blob.bin", "outside"):
            self.assertNotIn(secret, out)
        self.assertIn("plan.md (name matches)", self.reader.search("plan"))
        self.assertIn("no matches", self.reader.search("zebra"))

    def test_search_can_be_narrowed_and_capped(self):
        self.assertNotIn("todo.txt", self.reader.search("voice", "notes/plan.md"))
        with mock.patch.object(files, "SEARCH_HITS", 1):
            self.assertIn("first 1 hits shown", self.reader.search("voice"))

    def test_a_search_cut_short_by_time_says_so(self):
        with mock.patch.object(files, "SEARCH_SECONDS", -1):
            self.assertIn("narrow the path", self.reader.search("zebra"))


if __name__ == "__main__":
    unittest.main()
