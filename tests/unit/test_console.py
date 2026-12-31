"""The terminal console: commands, chat mode, call mode, Ctrl+C handling."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kaltsit.brain.shell import ShellRunner
from kaltsit.console import Console
from kaltsit.utils.errors import ConfigError, ProviderError


class Script:
    """Feeds scripted lines to ``read``; an exception instance is raised instead."""

    def __init__(self, *lines):
        self.lines = list(lines)
        self.prompts: list[str] = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if not self.lines:
            raise EOFError
        line = self.lines.pop(0)
        if isinstance(line, BaseException):
            raise line
        return line


class FakeAgent:
    def __init__(self, fail_on=None):
        self.turns: list[tuple[str, str]] = []
        self.fail_on = fail_on

    def respond(self, text, *, source):
        if text == self.fail_on:
            raise ProviderError("brain down")
        self.turns.append((text, source))
        return f"re: {text}"


class FakeCall:
    def __init__(self):
        self.runs = 0

    def run(self):
        self.runs += 1


class ConsoleCase(unittest.TestCase):
    def console(self, *lines, agent=None, build_call=None):
        self.out: list[str] = []
        self.agent = agent or FakeAgent()
        self.calls_built = 0
        self.call = FakeCall()

        def default_build():
            self.calls_built += 1
            return self.call

        self.read = Script(*lines)
        return Console(
            self.agent,
            memory_report=lambda: "turns 3\n",
            config_report=lambda: "[brain]\nengine = opencode\n",
            build_call=build_call or default_build,
            read=self.read,
            write=self.out.append,
        )

    def text(self):
        return "\n".join(self.out)


class TestCommands(ConsoleCase):
    def test_reports_with_or_without_slash(self):
        self.console("/memory", "config", "/quit").run()
        self.assertIn("turns 3", self.out)
        self.assertIn("[brain]\nengine = opencode", self.out)

    def test_help_lists_every_command(self):
        self.console("/help").run()
        for name in ("/chat", "/call", "/memory", "/config", "/help", "/quit"):
            self.assertIn(name, self.text())

    def test_unknown_command_says_so(self):
        self.console("/dance").run()
        self.assertIn("unknown command '/dance'", self.text())

    def test_quit_stops_reading(self):
        self.console("/quit", "/memory").run()
        self.assertNotIn("turns 3", self.out)

    def test_ctrl_c_at_the_prompt_quits(self):
        self.console(KeyboardInterrupt(), "/memory").run()
        self.assertNotIn("turns 3", self.out)

    def test_ctrl_c_in_chat_only_goes_back_to_the_prompt(self):
        self.console("/chat", KeyboardInterrupt(), "/memory").run()
        self.assertIn("turns 3", self.out)


class TestChat(ConsoleCase):
    def test_chat_uses_the_chat_style_until_ctrl_c(self):
        self.console("/chat", "hello", "", "how are you", KeyboardInterrupt(), "/memory").run()
        self.assertEqual(self.agent.turns, [("hello", "chat"), ("how are you", "chat")])
        self.assertIn("Kal'tsit> re: hello", self.out)
        self.assertIn("turns 3", self.out)  # back at the command prompt
        self.assertIn("you> ", self.read.prompts)

    def test_a_failed_turn_keeps_the_chat_open(self):
        self.console("/chat", "boom", "still here?", agent=FakeAgent(fail_on="boom")).run()
        self.assertIn("error: brain down", self.out)
        self.assertEqual(self.agent.turns, [("still here?", "chat")])

    def test_attach_then_a_line_sends_the_image(self):
        seen: list[tuple[str, list]] = []

        class ImageAgent(FakeAgent):
            def respond(self, text, *, source, images=None):
                seen.append((text, list(images or [])))
                return "seen"

        path = Path(tempfile.mkdtemp()) / "cat.png"
        path.write_bytes(b"png")
        self.console(
            "/chat", f"/attach {path}", "what is this?", KeyboardInterrupt(), agent=ImageAgent()
        ).run()
        self.assertIn("attached cat.png (image/png)", self.text())
        self.assertEqual(seen, [("what is this?", [seen[0][1][0]])])
        self.assertEqual(seen[0][1][0].name, "cat.png")

    def test_attach_keeps_the_picture_until_the_turn_succeeds(self):
        path = Path(tempfile.mkdtemp()) / "cat.png"
        path.write_bytes(b"png")
        seen: list[int] = []

        class Failing(FakeAgent):
            def respond(self, text, *, source, images=None):
                seen.append(len(images or []))
                if len(seen) == 1:
                    raise ProviderError("brain down")
                return "ok"

        self.console(
            "/chat", f"/attach {path}", "boom", "again", KeyboardInterrupt(), agent=Failing()
        ).run()
        self.assertEqual(seen, [1, 1])

    def test_attach_prints_usage_and_errors_cleanly(self):
        notes = Path(tempfile.mkdtemp()) / "notes.txt"
        notes.write_text("hi")
        self.console(
            "/chat",
            "/attach",
            "/attach /no/such/picture.png",
            f"/attach {notes}",
            KeyboardInterrupt(),
        ).run()
        self.assertIn("usage: /attach <image or PDF path>", self.text())
        self.assertIn("no image at /no/such/picture.png", self.text())
        self.assertIn("not a png, jpeg, webp or gif image", self.text())

    def test_attach_enforces_the_file_count_limit(self):
        seen: list[int] = []

        class ImageAgent(FakeAgent):
            def respond(self, text, *, source, images=None):
                seen.append(len(images or []))
                return "ok"

        folder = Path(tempfile.mkdtemp())
        first, second = folder / "a.png", folder / "b.png"
        first.write_bytes(b"png")
        second.write_bytes(b"png")
        with mock.patch("kaltsit.console.MAX_FILES", 1):
            self.console(
                "/chat",
                f"/attach {first}",
                f"/attach {second}",
                "hi",
                KeyboardInterrupt(),
                agent=ImageAgent(),
            ).run()
        self.assertIn("at most 1 files per line", self.text())
        self.assertEqual(seen, [1])

    def test_attach_pdf_queues_a_document(self):
        from tests.unit.test_documents import make_pdf

        seen: list[list[tuple[str, str]]] = []

        class DocAgent(FakeAgent):
            def respond(self, text, *, source, documents=None):
                seen.append([(d.name, d.text) for d in documents or []])
                return "ok"

        path = Path(tempfile.mkdtemp()) / "report.pdf"
        path.write_bytes(make_pdf("Hello PDF"))
        self.console(
            "/chat", f"/attach {path}", "summarize", KeyboardInterrupt(), agent=DocAgent()
        ).run()
        self.assertIn("attached report.pdf (PDF,", self.text())
        self.assertEqual(seen[0][0][0], "report.pdf")
        self.assertIn("Hello PDF", seen[0][0][1])

    def test_an_image_alone_can_be_sent(self):
        seen: list[str] = []

        class ImageAgent(FakeAgent):
            def respond(self, text, *, source, images=None):
                seen.append(text)
                return "seen"

        path = Path(tempfile.mkdtemp()) / "cat.png"
        path.write_bytes(b"png")
        self.console("/chat", f"/attach {path}", "", KeyboardInterrupt(), agent=ImageAgent()).run()
        self.assertEqual(seen, [""])

    def test_chat_turns_ask_in_the_terminal_before_a_command(self):
        answers: list[str] = []

        class CommandAgent(FakeAgent):
            runner = ShellRunner("ask", 10)

            def respond(self, text, *, source):
                answers.append(self.runner.run(text))
                return "done"

        agent = CommandAgent()
        self.console("/chat", "echo approved", "y", "echo refused", "n", agent=agent).run()
        self.assertEqual(answers[0], "exit 0\napproved")
        self.assertIn("denied", answers[1])
        self.assertIn("Kal'tsit wants to run:\n    echo refused", self.out)
        self.assertIn("run it? [y/N] ", self.read.prompts)


class TestCall(ConsoleCase):
    def test_call_is_built_once_and_reused(self):
        self.console("/call", "/call").run()
        self.assertEqual(self.calls_built, 1)
        self.assertEqual(self.call.runs, 2)

    def test_call_that_cannot_start_reports_why(self):
        def broken():
            raise ConfigError("no microphone")

        with self.assertLogs("kaltsit.console", level="ERROR") as logs:
            self.console("/call", "/memory", build_call=broken).run()
        self.assertIn("call unavailable: no microphone", self.out)
        self.assertIn("no microphone", "\n".join(logs.output))
        self.assertIn("turns 3", self.out)


class TestRestart(ConsoleCase):
    """``kaltsit restart`` arrives as a signal; ``request_restart`` is its handler."""

    def test_a_restart_while_waiting_at_the_prompt_ends_the_loop_at_once(self):
        console = self.console()
        console.read = lambda prompt: console.request_restart() or "/memory"
        self.assertTrue(console.run())
        self.assertNotIn("turns 3", self.out)
        self.assertIn("\nrestarting...", self.out)

    def test_a_restart_mid_turn_waits_for_the_reply(self):
        console = self.console("/chat", "hello", "never read")

        class RestartMidTurn(FakeAgent):
            def respond(self, text, *, source):
                console.request_restart()
                return super().respond(text, source=source)

        console.agent = RestartMidTurn()
        self.assertTrue(console.run())
        self.assertIn("Kal'tsit> re: hello", self.out)
        self.assertEqual(console.agent.turns, [("hello", "chat")])
        self.assertEqual(self.read.lines, ["never read"])

    def test_a_restart_during_a_call_waits_for_the_hang_up(self):
        console = self.console("/call", "/memory")

        class RestartMidCall(FakeCall):
            def run(self):
                console.request_restart()

        self.call = RestartMidCall()
        console.build_call = lambda: self.call
        self.assertTrue(console.run())
        self.assertIn("\nrestart requested: Kal'tsit restarts when you hang up", self.out)
        self.assertNotIn("turns 3", self.out)

    def test_a_normal_quit_is_not_a_restart(self):
        self.assertFalse(self.console("/quit").run())


if __name__ == "__main__":
    unittest.main()
