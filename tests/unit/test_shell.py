"""run_command: approval modes, timeouts that kill the whole command, clipped output."""

from __future__ import annotations

import asyncio
import tempfile
import threading
import time
import unittest
from pathlib import Path

from kaltsit.brain import shell
from kaltsit.brain.shell import ShellRunner, with_approver


class Approver:
    def __init__(self, answer: bool) -> None:
        self.answer = answer
        self.asked: list[str] = []

    def __call__(self, command: str) -> bool:
        self.asked.append(command)
        return self.answer


class TestModes(unittest.TestCase):
    def setUp(self):
        self.cwd = Path(tempfile.mkdtemp())

    def runner(self, approval="ask", timeout=10.0):
        return ShellRunner(approval, timeout, cwd=self.cwd)

    def test_auto_runs_without_asking(self):
        out = self.runner("auto").run("echo hi; pwd")
        self.assertEqual(out.splitlines(), ["exit 0", "hi", str(self.cwd)])

    def test_ask_with_nobody_to_ask_refuses(self):
        out = self.runner().run("touch made")
        self.assertIn("denied", out)
        self.assertFalse((self.cwd / "made").exists())

    def test_ask_runs_only_after_a_yes(self):
        yes, no = Approver(True), Approver(False)
        runner = self.runner()
        self.assertIn("denied", with_approver(no, runner.run, "touch made"))
        self.assertFalse((self.cwd / "made").exists())
        self.assertEqual(with_approver(yes, runner.run, "touch made"), "exit 0")
        self.assertTrue((self.cwd / "made").exists())
        self.assertEqual(yes.asked, ["touch made"])

    def test_turn_approver_wins_over_the_remote_one(self):
        runner, remote, local = self.runner(), Approver(True), Approver(False)
        runner.remote_approver = remote
        with_approver(local, runner.run, "true")
        self.assertEqual((local.asked, remote.asked), (["true"], []))
        runner.run("true")  # outside a turn approver: falls back to the remote one
        self.assertEqual(remote.asked, ["true"])

    def test_turn_approver_is_reset_afterwards(self):
        with_approver(Approver(True), lambda: None)
        self.assertIsNone(shell._approver.get())

    def test_asyncio_to_thread_carries_the_turn_approver(self):
        # Discord runs turns with asyncio.to_thread, which copies the context.
        runner, yes = self.runner(), Approver(True)

        async def turn():
            return await asyncio.to_thread(runner.run, "true")

        self.assertEqual(with_approver(yes, asyncio.run, turn()), "exit 0")
        self.assertEqual(yes.asked, ["true"])

    def test_a_plain_thread_does_not_inherit_it(self):
        seen = []
        runner = self.runner()
        thread = threading.Thread(target=lambda: seen.append(runner.run("true")))
        with_approver(Approver(True), lambda: (thread.start(), thread.join()))
        self.assertIn("denied", seen[0])

    def test_empty_command(self):
        self.assertIn("needs a command", self.runner("auto").run("  "))


class TestExecution(unittest.TestCase):
    def test_exit_status_and_stderr_are_reported(self):
        out = ShellRunner("auto", 10).run("echo oops >&2; exit 3")
        self.assertEqual(out.splitlines(), ["exit 3", "oops"])

    def test_timeout_kills_the_command_and_its_children(self):
        marker = Path(tempfile.mkdtemp()) / "late"
        started = time.monotonic()
        out = ShellRunner("auto", 0.5).run(f"(sleep 2; touch {marker}) & sleep 5")
        self.assertLess(time.monotonic() - started, 3)
        self.assertIn("killed after 0.5s timeout", out)
        time.sleep(2.5)
        self.assertFalse(marker.exists())

    def test_long_output_keeps_head_and_tail(self):
        out = ShellRunner("auto", 10).run("echo START; yes x | head -c 20000; echo END")
        self.assertLess(len(out), shell.OUTPUT_CHARS + 200)
        self.assertIn("START", out)
        self.assertIn("END", out)
        self.assertIn("chars cut", out)


if __name__ == "__main__":
    unittest.main()
