"""``kaltsit skills install google-workspace``: gwscli install, sign-in, skills."""

from __future__ import annotations

import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kaltsit import cli, skill_setup


class SetupCase(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp()) / "kaltsit"
        self.home.mkdir()
        patcher = mock.patch("kaltsit.config.CONFIG_HOME", self.home)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.out: list[str] = []
        self.write = self.out.append
        self.commands: list[list[str]] = []

    def fake_run(self, code: int = 0):
        def run(command):
            self.commands.append(list(command))
            return code

        return run


class TestHelpers(unittest.TestCase):
    def test_the_loopback_port_is_read_from_the_auth_url(self):
        url = (
            "https://accounts.google.com/o/oauth2/v2/auth?client_id=x&redirect_uri="
            "http%3A%2F%2F127.0.0.1%3A8765%2Fcallback&response_type=code"
        )
        self.assertEqual(skill_setup.loopback_port(url), 8765)
        self.assertEqual(skill_setup.loopback_port("http://127.0.0.1:9999/cb"), 9999)
        self.assertIsNone(skill_setup.loopback_port("no url here"))

    def test_the_tunnel_line_names_the_port_and_this_machine(self):
        line = skill_setup.tunnel_line(8765)
        self.assertIn("ssh -N -L 8765:127.0.0.1:8765 ", line)


class TestSignedIn(unittest.TestCase):
    def status(self, returncode: int, stdout: str):
        done = subprocess.CompletedProcess(["gwscli"], returncode, stdout=stdout, stderr="")
        with mock.patch("kaltsit.skill_setup.subprocess.run", return_value=done) as run:
            return skill_setup.signed_in("/g"), run

    def test_a_logged_in_user_counts(self):
        ok, run = self.status(0, "Granted ...\nLogged in as the following user:\n")
        self.assertTrue(ok)
        self.assertEqual(run.call_args[0][0], ["/g", "auth", "status"])

    def test_no_logged_in_user_does_not_count_even_with_exit_zero(self):
        ok, _ = self.status(0, "No logged in user found.\n")
        self.assertFalse(ok)

    def test_a_nonzero_exit_does_not_count(self):
        ok, _ = self.status(1, "Logged in as the following user:\n")
        self.assertFalse(ok)


class TestInstall(SetupCase):
    def patch(self, **values):
        for name, value in values.items():
            patcher = mock.patch.object(skill_setup, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_already_installed_and_signed_in_installs_the_skill(self):
        self.patch(
            gwscli_path=lambda: "/usr/local/bin/gwscli",
            signed_in=lambda path: True,
            _run=self.fake_run(),
        )
        code = skill_setup.install("google-workspace", write=self.write)
        self.assertEqual(code, 0)
        self.assertEqual(
            self.commands,
            [
                [
                    "/usr/local/bin/gwscli",
                    "skills",
                    "install",
                    "--dir",
                    str(self.home / "skills"),
                    "--overwrite",
                ]
            ],
        )
        text = "\n".join(self.out)
        self.assertIn("already signed in", text)
        self.assertIn("installed the gwscli skill", text)
        self.assertIn("kaltsit restart", text)

    def test_installs_gwscli_when_missing(self):
        self.patch(
            gwscli_path=mock.Mock(side_effect=[None, "/home/u/.local/bin/gwscli"]),
            signed_in=lambda path: True,
            _run=self.fake_run(),
        )
        code = skill_setup.install("google-workspace", write=self.write)
        self.assertEqual(code, 0)
        self.assertEqual(self.commands[0], ["bash", "-c", skill_setup.INSTALL_COMMAND])
        self.assertEqual(
            self.commands[1][:4], ["/home/u/.local/bin/gwscli", "skills", "install", "--dir"]
        )

    def test_a_failed_installer_stops(self):
        self.patch(gwscli_path=lambda: None, _run=self.fake_run(1))
        self.assertEqual(skill_setup.install("google-workspace", write=self.write), 1)
        self.assertIn("installer failed", "\n".join(self.out))

    def test_sign_in_runs_when_not_signed_in(self):
        calls: list[str] = []
        self.patch(
            gwscli_path=lambda: "/g",
            signed_in=lambda path: False,
            _login=lambda gws, write: calls.append(gws) or 0,
            _run=self.fake_run(),
        )
        self.assertEqual(skill_setup.install("google-workspace", write=self.write), 0)
        self.assertEqual(calls, ["/g"])

    def test_a_failed_sign_in_stops_and_explains(self):
        self.patch(
            gwscli_path=lambda: "/g",
            signed_in=lambda path: False,
            _login=lambda gws, write: 1,
            _run=self.fake_run(),
        )
        self.assertEqual(skill_setup.install("google-workspace", write=self.write), 1)
        text = "\n".join(self.out)
        self.assertIn("sign-in failed", text)
        self.assertIn("~/.config/gwscli", text)

    def test_unknown_recipe(self):
        self.assertEqual(skill_setup.install("nope", write=self.write), 2)
        self.assertIn("unknown skill", "\n".join(self.out))


class TestCommand(SetupCase):
    def test_parser_accepts_skills_install(self):
        args = cli.build_parser().parse_args(["skills", "install", "google-workspace"])
        self.assertEqual((args.action, args.name), ("install", "google-workspace"))

    def test_missing_name_prints_usage(self):
        err = io.StringIO()
        with mock.patch("sys.stderr", err):
            self.assertEqual(cli.main(["skills", "install"]), 2)
        self.assertIn("usage: kaltsit skills install", err.getvalue())

    def test_help_lists_the_skills_command(self):
        self.assertIn("skills install NAME", cli.HELP)


if __name__ == "__main__":
    unittest.main()
