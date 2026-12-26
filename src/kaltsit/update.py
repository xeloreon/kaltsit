"""``kaltsit update``: install the newest GitHub release, then restart.

Only for the ``.deb`` install: the release's ``.deb`` is checked against its
``SHA256SUMS`` before ``apt`` sees it, so a broken or tampered download is never
installed. A source checkout updates with ``git pull`` instead.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import ssl
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from kaltsit import __version__, processes
from kaltsit.utils.env import clean_env

REPO = "xeloreon/kaltsit"
LATEST_RELEASE = f"https://api.github.com/repos/{REPO}/releases/latest"


class UpdateError(Exception):
    pass


def parse_version(text: str) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in text.strip().lstrip("v").split("."))
    except ValueError:
        raise UpdateError(f"not a version: {text!r}") from None


def latest_release(get: Callable[[str], bytes]) -> tuple[str, dict[str, str]]:
    """The newest release's version and its files (name -> download URL)."""
    try:
        release = json.loads(get(LATEST_RELEASE))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise UpdateError("no release has been published yet") from None
        raise UpdateError(f"GitHub answered {exc.code}") from None
    version = str(release["tag_name"]).lstrip("v")
    assets = {asset["name"]: asset["browser_download_url"] for asset in release["assets"]}
    return version, assets


def update(
    get: Callable[[str], bytes] | None = None,
    install: Callable[[Path], int] | None = None,
    current: str = __version__,
) -> int:
    get = get or _get
    install = install or _apt_install
    if not getattr(sys, "frozen", False):
        print("this Kal'tsit runs from source; update it with `git pull`", file=sys.stderr)
        return 1
    try:
        version, assets = latest_release(get)
        if parse_version(version) <= parse_version(current):
            print(f"Kal'tsit is up to date ({current})")
            return 0
        print(f"updating Kal'tsit {current} -> {version}")
        folder = Path(tempfile.mkdtemp(prefix="kaltsit-update-"))
        try:
            deb = _download_verified(get, assets, version, folder)
            if install(deb) != 0:
                raise UpdateError("apt install failed; Kal'tsit was not updated")
        finally:
            shutil.rmtree(folder, ignore_errors=True)
    except (UpdateError, urllib.error.URLError, OSError, KeyError, ValueError) as exc:
        print(f"update failed: {exc}", file=sys.stderr)
        return 1
    print(f"Kal'tsit {version} installed")
    for line in processes.restart_all():
        print(line)
    return 0


def _download_verified(
    get: Callable[[str], bytes], assets: dict[str, str], version: str, folder: Path
) -> Path:
    name = f"kaltsit_{version}_amd64.deb"
    if name not in assets or "SHA256SUMS" not in assets:
        raise UpdateError(f"release {version} has no {name} or SHA256SUMS")
    sums = get(assets["SHA256SUMS"]).decode()
    expected = next(
        (line.split()[0] for line in sums.splitlines() if line.strip().endswith(name)), None
    )
    if expected is None:
        raise UpdateError(f"SHA256SUMS does not list {name}")
    data = get(assets[name])
    if hashlib.sha256(data).hexdigest() != expected:
        raise UpdateError(f"{name} does not match its SHA256SUMS; not installing it")
    deb = folder / name
    deb.write_bytes(data)
    # apt reads the file as its own `_apt` user, which a private temp folder shuts out.
    folder.chmod(0o755)
    deb.chmod(0o644)
    return deb


def _apt_install(deb: Path) -> int:
    command = ["apt", "install", "-y", str(deb)]
    if os.geteuid() != 0:
        command.insert(0, "sudo")
    return subprocess.run(command, env=clean_env()).returncode


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": f"kaltsit/{__version__}"})
    with urllib.request.urlopen(request, timeout=60, context=_tls()) as response:
        return response.read()


def _tls() -> ssl.SSLContext:
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())
