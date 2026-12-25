"""``kaltsit restart``: finding the open consoles and restarting everything."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kaltsit import gateways, processes

#: Looks like a Kal'tsit console to /proc: its command line ends in `kaltsit`.
FAKE_CONSOLE = [sys.executable, "-c", "import time; time.sleep(30)", "kaltsit"]


class ProcessesCase(unittest.TestCase):
    def setUp(self):
        self.state = Path(tempfile.mkdtemp())
        for target in ("kaltsit.processes.STATE_HOME", "kaltsit.gateways.STATE_HOME"):
            patcher = mock.patch(target, self.state)
            patcher.start()
            self.addCleanup(patcher.stop)

    def spawn(self, command):
        child = subprocess.Popen(command)
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        (processes.consoles_dir()).mkdir(parents=True, exist_ok=True)
        (processes.consoles_dir() / str(child.pid)).touch()
        return child


class TestOpenConsoles(ProcessesCase):
    def test_register_records_this_pid(self):
        path = processes.register_console()
        self.assertEqual(path, self.state / "consoles" / str(os.getpid()))
        self.assertTrue(path.exists())

    def test_a_live_console_is_found(self):
        child = self.spawn(FAKE_CONSOLE)
        self.assertEqual(processes.open_consoles(), [child.pid])

    def test_entries_that_are_not_consoles_are_dropped(self):
        not_kaltsit = self.spawn([sys.executable, "-c", "import time; time.sleep(30)"])
        gateway = self.spawn([*FAKE_CONSOLE, "gateway", "discord", "run"])
        (processes.consoles_dir() / "999999999").touch()
        self.assertEqual(processes.open_consoles(), [])
        self.assertEqual(list(processes.consoles_dir().iterdir()), [])
        del not_kaltsit, gateway


class TestRestartAll(ProcessesCase):
    def test_nothing_running(self):
        self.assertEqual(processes.restart_all(), ["nothing is running"])

    def test_consoles_get_the_restart_signal(self):
        child = self.spawn(FAKE_CONSOLE)
        with mock.patch("kaltsit.processes.os.kill") as kill:
            lines = processes.restart_all()
        kill.assert_called_with(child.pid, signal.SIGUSR1)
        self.assertEqual(lines, ["1 open console restarting (after any reply in progress)"])

    def test_running_gateways_are_restarted(self):
        with (
            mock.patch("kaltsit.gateways.running", return_value=4321),
            mock.patch("kaltsit.gateways.restart", return_value=(True, "restarted")) as restart,
        ):
            self.assertEqual(processes.restart_all(), ["restarted"])
        restart.assert_called_once_with("discord")


class TestGatewayRestart(ProcessesCase):
    def test_restart_keeps_the_flags_it_was_started_with(self):
        sleeper = [sys.executable, "-c", "import time; time.sleep(30)"]
        with (
            mock.patch("kaltsit.gateways.STARTUP_CHECK", 0.5),
            mock.patch("kaltsit.gateways.self_command", return_value=sleeper),
            mock.patch("kaltsit.gateways._is_gateway", return_value=True),
        ):
            gateways.start("discord", ["--engine", "opencode"])
            self.addCleanup(gateways.stop, "discord")
            first = gateways.running("discord")
            with mock.patch("kaltsit.gateways.start", wraps=gateways.start) as start:
                ok, message = gateways.restart("discord")
        self.assertTrue(ok, message)
        self.assertIn("discord gateway restarted", message)
        self.assertNotEqual(gateways.running("discord"), first)
        start.assert_called_once_with("discord", ["--engine", "opencode"])


if __name__ == "__main__":
    unittest.main()
