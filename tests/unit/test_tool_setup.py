"""``kaltsit tools``: the list and the interactive web search setup."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kaltsit import cli, tool_setup


class Script:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts: list[str] = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.answers.pop(0) if self.answers else ""


class ToolsCase(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp()) / "kaltsit"
        self.home.mkdir()
        patcher = mock.patch("kaltsit.config.CONFIG_HOME", self.home)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.out: list[str] = []
        self.write = self.out.append

    def env(self) -> dict[str, str]:
        path = self.home / ".env"
        if not path.is_file():
            return {}
        return tool_setup.config.load_dotenv(path, {})

    def put_env(self, **values: str) -> None:
        (self.home / ".env").write_text(
            "\n".join(f"{key}={value}" for key, value in values.items()) + "\n"
        )


class TestList(ToolsCase):
    def test_keyless_by_default(self):
        [line] = tool_setup.list_lines()
        self.assertIn("web search", line)
        self.assertIn("keyless", line)

    def test_key_set(self):
        self.put_env(KEENABLE_API_KEY="key")
        [line] = tool_setup.list_lines()
        self.assertIn("key set", line)


class TestEnvFile(ToolsCase):
    def test_append_and_replace(self):
        path = self.home / ".env"
        path.write_text("# note\nBRAIN_ENGINE=gemma\n")
        tool_setup.set_env_value(path, "KEENABLE_API_KEY", "k1")
        tool_setup.set_env_value(path, "BRAIN_ENGINE", "opencode")
        self.assertEqual(path.read_text(), "# note\nBRAIN_ENGINE=opencode\nKEENABLE_API_KEY=k1\n")


class TestWebSetup(ToolsCase):
    def test_saves_a_key(self):
        read = Script("secret-key")
        self.assertEqual(tool_setup.setup_web(read, self.write), 0)
        self.assertEqual(self.env()["KEENABLE_API_KEY"], "secret-key")
        self.assertIn("kaltsit restart", "\n".join(self.out))

    def test_empty_keeps_keyless(self):
        self.assertEqual(tool_setup.setup_web(Script(""), self.write), 0)
        self.assertNotIn("KEENABLE_API_KEY", self.env())
        self.assertIn("keyless", "\n".join(self.out))

    def test_enter_keeps_an_existing_key(self):
        self.put_env(KEENABLE_API_KEY="old")
        read = Script("")
        self.assertEqual(tool_setup.setup_web(read, self.write), 0)
        self.assertEqual(self.env()["KEENABLE_API_KEY"], "old")
        self.assertIn("Enter keeps it", read.prompts[0])


class TestDispatch(ToolsCase):
    def test_aliases(self):
        self.assertEqual(tool_setup.ALIASES["web-search"], "web")
        self.assertEqual(tool_setup.setup("web-search", Script(""), self.write), 0)

    def test_an_unknown_name_is_refused(self):
        self.assertEqual(tool_setup.setup("calendar", Script(), self.write), 2)
        self.assertIn("unknown tool", "\n".join(self.out))


class TestCommand(ToolsCase):
    def test_parser_accepts_setup_and_bare_tools(self):
        args = cli.build_parser().parse_args(["tools", "setup", "web"])
        self.assertEqual((args.action, args.name), ("setup", "web"))
        args = cli.build_parser().parse_args(["tools"])
        self.assertIsNone(args.action)

    def test_tools_prints_the_lines(self):
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            self.assertEqual(cli.main(["tools"]), 0)
        self.assertIn("web search", out.getvalue())

    def test_tools_list_is_gone(self):
        with mock.patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit) as exit_:
            cli.build_parser().parse_args(["tools", "list"])
        self.assertEqual(exit_.exception.code, 2)

    def test_setup_without_a_name_prints_usage(self):
        err = io.StringIO()
        with mock.patch("sys.stderr", err):
            self.assertEqual(cli.main(["tools", "setup"]), 2)
        self.assertIn("usage: kaltsit tools setup", err.getvalue())

    def test_help_names_the_tools_command(self):
        self.assertIn("tools setup web", cli.HELP)
        self.assertNotIn("tools setup calendar", cli.HELP)


if __name__ == "__main__":
    unittest.main()
