"""``kaltsit update``: version check, checksum, install, restart."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import unittest
import urllib.error
from unittest import mock

from kaltsit import update

DEB = b"pretend this is a .deb"
SUMS = f"{hashlib.sha256(DEB).hexdigest()}  kaltsit_0.2.0_amd64.deb\n".encode()


def release(tag="v0.2.0"):
    return json.dumps(
        {
            "tag_name": tag,
            "assets": [
                {"name": "kaltsit_0.2.0_amd64.deb", "browser_download_url": "https://x/deb"},
                {"name": "SHA256SUMS", "browser_download_url": "https://x/sums"},
            ],
        }
    ).encode()


class FakeGitHub:
    def __init__(self, latest=None, deb=DEB, sums=SUMS):
        self.files = {
            update.LATEST_RELEASE: latest or release(),
            "https://x/deb": deb,
            "https://x/sums": sums,
        }

    def __call__(self, url):
        value = self.files[url]
        if isinstance(value, Exception):
            raise value
        return value


class UpdateCase(unittest.TestCase):
    def setUp(self):
        self.out, self.err = io.StringIO(), io.StringIO()
        self.installed = []
        for patcher in (
            mock.patch("sys.stdout", self.out),
            mock.patch("sys.stderr", self.err),
            mock.patch.object(sys, "frozen", True, create=True),
            mock.patch("kaltsit.processes.restart_all", return_value=["nothing is running"]),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def install(self, deb):
        self.installed.append((deb.name, deb.read_bytes(), oct(deb.stat().st_mode & 0o777)))
        return 0

    def run_update(self, github, current="0.1.0"):
        return update.update(get=github, install=self.install, current=current)


class TestUpdate(UpdateCase):
    def test_versions_compare_as_numbers(self):
        self.assertGreater(update.parse_version("v0.10.0"), update.parse_version("0.9.1"))

    def test_up_to_date(self):
        self.assertEqual(self.run_update(FakeGitHub(release("v0.1.0"))), 0)
        self.assertIn("up to date (0.1.0)", self.out.getvalue())
        self.assertEqual(self.installed, [])

    def test_a_newer_release_is_verified_installed_and_restarted(self):
        self.assertEqual(self.run_update(FakeGitHub()), 0)
        self.assertEqual(self.installed, [("kaltsit_0.2.0_amd64.deb", DEB, "0o644")])
        out = self.out.getvalue()
        self.assertIn("updating Kal'tsit 0.1.0 -> 0.2.0", out)
        self.assertIn("Kal'tsit 0.2.0 installed", out)
        self.assertIn("nothing is running", out)

    def test_a_download_that_fails_its_checksum_is_never_installed(self):
        self.assertEqual(self.run_update(FakeGitHub(deb=b"tampered")), 1)
        self.assertEqual(self.installed, [])
        self.assertIn("does not match its SHA256SUMS", self.err.getvalue())

    def test_no_release_yet(self):
        missing = urllib.error.HTTPError(update.LATEST_RELEASE, 404, "Not Found", None, None)
        self.assertEqual(self.run_update(FakeGitHub(latest=missing)), 1)
        self.assertIn("no release has been published yet", self.err.getvalue())

    def test_a_failed_apt_install_is_reported_and_nothing_restarts(self):
        with mock.patch("kaltsit.processes.restart_all") as restart:
            code = update.update(get=FakeGitHub(), install=lambda deb: 100, current="0.1.0")
        self.assertEqual(code, 1)
        self.assertIn("apt install failed", self.err.getvalue())
        restart.assert_not_called()

    def test_a_source_checkout_is_told_to_git_pull(self):
        with mock.patch.object(sys, "frozen", False):
            self.assertEqual(self.run_update(FakeGitHub()), 1)
        self.assertIn("git pull", self.err.getvalue())


if __name__ == "__main__":
    unittest.main()
