"""`kaltsit logs`: the last 100 lines, and -f following the file across rotation."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kaltsit.cli import main
from kaltsit.utils import logs


def numbered(count: int, start: int = 0) -> str:
    return "".join(f"line {n}\n" for n in range(start, start + count))


class TestTail(unittest.TestCase):
    def setUp(self):
        self.path = Path(tempfile.mkdtemp()) / "kaltsit.log"

    def test_prints_only_the_last_100_lines(self):
        self.path.write_text(numbered(150))
        out: list[str] = []
        logs.tail(self.path, out.append)
        self.assertEqual(len(out), 100)
        self.assertEqual((out[0], out[-1]), ("line 50\n", "line 149\n"))

    def test_a_short_log_prints_whole(self):
        self.path.write_text(numbered(3))
        out: list[str] = []
        logs.tail(self.path, out.append)
        self.assertEqual("".join(out), numbered(3))


class TestFollow(unittest.TestCase):
    def setUp(self):
        self.path = Path(tempfile.mkdtemp()) / "kaltsit.log"
        self.path.write_text(numbered(2))

    def run_follow(self, steps):
        """Each sleep runs the next step; the last one stops it like Ctrl+C."""
        out: list[str] = []
        pending = list(steps)

        def sleep(_seconds):
            if not pending:
                raise KeyboardInterrupt
            pending.pop(0)()

        logs.follow(self.path, out.append, sleep=sleep)
        return "".join(out)

    def append(self, text):
        return lambda: self.path.open("a").write(text)

    def test_prints_the_tail_then_new_lines(self):
        printed = self.run_follow([self.append("live 1\n"), self.append("live 2\n")])
        self.assertEqual(printed, numbered(2) + "live 1\nlive 2\n")

    def test_keeps_following_after_rotation(self):
        def rotate():
            self.path.rename(self.path.with_suffix(".log.1"))
            self.path.write_text("after rotation\n")

        printed = self.run_follow([self.append("before\n"), rotate])
        self.assertEqual(printed, numbered(2) + "before\nafter rotation\n")


class TestCommand(unittest.TestCase):
    def setUp(self):
        self.path = Path(tempfile.mkdtemp()) / "kaltsit.log"
        patcher = mock.patch("kaltsit.cli.LOG_FILE", self.path)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_kaltsit_logs_prints_the_tail(self):
        self.path.write_text(numbered(5))
        with mock.patch("sys.stdout", io.StringIO()) as out:
            self.assertEqual(main(["logs"]), 0)
        self.assertEqual(out.getvalue(), numbered(5))

    def test_no_log_yet_says_so(self):
        with mock.patch("sys.stderr", io.StringIO()) as err:
            self.assertEqual(main(["logs"]), 1)
        self.assertIn("no log yet", err.getvalue())

    def test_logs_needs_no_config(self):
        self.path.write_text("x\n")
        with (
            mock.patch("kaltsit.cli.ensure_config_home") as ensure,
            mock.patch("sys.stdout", io.StringIO()),
        ):
            main(["logs"])
        ensure.assert_not_called()


if __name__ == "__main__":
    unittest.main()
