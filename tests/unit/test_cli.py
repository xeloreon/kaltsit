"""CLI wiring: the local call fails with a clear error when audio is missing."""

from __future__ import annotations

import io
import logging
import stat
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from kaltsit import __version__
from kaltsit.cli import HELP, build_call_pipeline, build_parser, configure_logging, main
from kaltsit.config import Config
from kaltsit.utils.errors import AudioError


class TestBuildPipeline(unittest.TestCase):
    def test_missing_audio_stack_is_an_audio_error(self):
        config = Config.from_env({}, load_env_file=False, load_config_file=False)
        # A None entry makes the import fail, like sounddevice without PortAudio;
        # drop the cached capture module so the import actually runs.
        modules = {"sounddevice": None, "kaltsit.local_gateway.capture": None}
        with mock.patch.dict(sys.modules, modules):
            with self.assertRaises(AudioError) as ctx:
                build_call_pipeline(config, agent=None)
        self.assertIn("PortAudio", str(ctx.exception))


class TestLogging(unittest.TestCase):
    def setUp(self):
        self.log_file = Path(tempfile.mkdtemp()) / "state" / "kaltsit.log"
        root = logging.getLogger()
        saved = (root.level, list(root.handlers))
        self.terminal = io.StringIO()
        for patcher in (
            mock.patch("kaltsit.cli.LOG_FILE", self.log_file),
            mock.patch("sys.stderr", self.terminal),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self.restore, root, saved)

    def restore(self, root, saved):
        for handler in root.handlers:
            if handler not in saved[1]:
                handler.close()
        root.setLevel(saved[0])
        root.handlers[:] = saved[1]

    def emit_every_level(self):
        log = logging.getLogger("kaltsit.test")
        log.debug("a debug line")
        log.info("an info line")
        log.warning("a warning line")
        log.error("an error line")

    def test_the_file_follows_log_level_and_the_terminal_shows_only_warnings(self):
        configure_logging(False, "INFO")
        self.emit_every_level()
        written = self.log_file.read_text(encoding="utf-8")
        self.assertNotIn("a debug line", written)
        for line in ("an info line", "a warning line", "an error line"):
            self.assertIn(line, written)
        shown = self.terminal.getvalue()
        self.assertNotIn("an info line", shown)
        self.assertIn("a warning line", shown)
        self.assertEqual(stat.S_IMODE(self.log_file.stat().st_mode), 0o600)

    def test_debug_level_writes_debug_to_the_file(self):
        configure_logging(False, "DEBUG")
        self.emit_every_level()
        self.assertIn("a debug line", self.log_file.read_text(encoding="utf-8"))
        self.assertNotIn("an info line", self.terminal.getvalue())

    def test_verbose_shows_debug_in_the_terminal(self):
        configure_logging(True, "INFO")
        self.emit_every_level()
        self.assertIn("a debug line", self.terminal.getvalue())


class TestCommandLine(unittest.TestCase):
    def test_help_lists_every_command_and_flag(self):
        out = io.StringIO()
        with mock.patch("sys.stdout", out), self.assertRaises(SystemExit) as exit_:
            main(["-h"])
        self.assertEqual(exit_.exception.code, 0)
        self.assertEqual(out.getvalue(), HELP)
        for item in (
            "gateway discord start",
            "gateway discord stop",
            "tools setup web",
            "logs -f",
            "--engine",
            "--config",
            "--memory-stats",
            "--verbose",
            "--version",
            "--help",
        ):
            self.assertIn(item, HELP)

    def test_help_works_after_a_command_too(self):
        out = io.StringIO()
        with mock.patch("sys.stdout", out), self.assertRaises(SystemExit):
            main(["gateway", "-h"])
        self.assertEqual(out.getvalue(), HELP)

    def test_removed_flags_are_rejected(self):
        for flag in (["--text", "hi"], ["--discord"], ["--print-config"]):
            with mock.patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit) as exit_:
                build_parser().parse_args(flag)
            self.assertEqual(exit_.exception.code, 2, flag)


class TestVersion(unittest.TestCase):
    def test_version_comes_from_pyproject(self):
        pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
        declared = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
        self.assertEqual(__version__, declared)


if __name__ == "__main__":
    unittest.main()
