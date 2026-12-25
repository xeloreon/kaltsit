"""Background gateways: pid files, the recycled-pid guard, start and stop."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kaltsit import gateways
from kaltsit.cli import main

#: Stands in for `kaltsit`: sleeps, and exits on SIGTERM like the real gateway.
SLEEPER = [sys.executable, "-c", "import time; time.sleep(30)"]
#: Stands in for a gateway that dies at startup (bad token, missing key).
CRASHER = [sys.executable, "-c", "raise SystemExit(3)"]


class GatewayTestCase(unittest.TestCase):
    def setUp(self):
        self.state = Path(tempfile.mkdtemp())
        for patcher in (
            mock.patch("kaltsit.gateways.STATE_HOME", self.state),
            mock.patch("kaltsit.gateways.STARTUP_CHECK", 0.5),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(gateways.stop, "discord")


class TestStatus(GatewayTestCase):
    def test_nothing_running_by_default(self):
        self.assertIsNone(gateways.running("discord"))
        self.assertEqual(gateways.status_lines(), ["discord   stopped"])

    def test_a_pid_that_is_not_a_gateway_is_ignored_and_cleaned_up(self):
        # Our own pid is alive but is not `kaltsit gateway discord run`, like a
        # recycled pid; it must never be reported (or signalled) as the gateway.
        gateways.pid_file("discord").write_text(f"{os.getpid()}\n")
        self.assertIsNone(gateways.running("discord"))
        self.assertFalse(gateways.pid_file("discord").exists())


class TestStartStop(GatewayTestCase):
    def test_start_then_stop(self):
        with mock.patch("kaltsit.gateways._self_command", return_value=SLEEPER):
            ok, message = gateways.start("discord", [])
        self.assertTrue(ok, message)
        pid = gateways.running("discord")
        self.assertIsNotNone(pid)
        self.assertIn(f"running (pid {pid})", gateways.status_lines()[0])

        again_ok, again = gateways.start("discord", [])
        self.assertTrue(again_ok)
        self.assertIn("already running", again)

        ok, message = gateways.stop("discord")
        self.assertEqual((ok, message), (True, "discord gateway stopped"))
        self.assertIsNone(gateways.running("discord"))
        self.assertFalse(gateways.pid_file("discord").exists())

    def test_a_gateway_that_dies_at_startup_is_reported(self):
        with mock.patch("kaltsit.gateways._self_command", return_value=CRASHER):
            ok, message = gateways.start("discord", [])
        self.assertFalse(ok)
        self.assertIn("exited at startup (code 3)", message)
        self.assertFalse(gateways.pid_file("discord").exists())

    def test_stop_when_nothing_runs(self):
        self.assertEqual(gateways.stop("discord"), (True, "discord gateway is not running"))


class TestCommands(GatewayTestCase):
    def run_main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_kaltsit_gateway_lists_the_gateways(self):
        self.assertEqual(self.run_main("gateway"), (0, "discord   stopped\n", ""))

    def test_a_gateway_needs_start_or_stop(self):
        code, _, err = self.run_main("gateway", "discord")
        self.assertEqual(code, 2)
        self.assertIn("start|stop", err)

    def test_start_passes_engine_and_config_on(self):
        with mock.patch("kaltsit.gateways.start", return_value=(True, "ok")) as start:
            self.run_main("--engine", "opencode", "gateway", "discord", "start")
        start.assert_called_once_with("discord", ["--engine", "opencode"])


if __name__ == "__main__":
    unittest.main()
