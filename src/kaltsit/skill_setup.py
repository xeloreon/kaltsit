"""``kaltsit skills install google-workspace``: gwscli plus its agent skill.

The recipe installs Google's Workspace CLI (if missing), signs it in through
``gwscli auth login`` (printing the SSH tunnel line for a laptop browser when the
URL comes out on a headless machine), and installs gwscli's skill into
``~/.config/kaltsit/skills/``, where ``SkillLibrary`` picks it up at startup.
"""

from __future__ import annotations

import getpass
import re
import shutil
import socket
import subprocess
import sys
import urllib.parse
from collections.abc import Callable
from pathlib import Path

from kaltsit import config

Read = Callable[[str], str]
Write = Callable[[str], None]

INSTALL_SCRIPT = "https://dl.google.com/workspace-cli/install.sh"
INSTALL_COMMAND = f"curl -fsSL {INSTALL_SCRIPT} | bash"


def gwscli_path() -> str | None:
    """Where gwscli is: on PATH, or at the installer's default ``~/.local/bin``."""
    found = shutil.which("gwscli")
    if found:
        return found
    local = Path.home() / ".local" / "bin" / "gwscli"
    return str(local) if local.is_file() else None


def _run(command: list[str]) -> int:
    return subprocess.run(command).returncode


def _install_gwscli(write: Write) -> str | None:
    write(f"gwscli not found; installing it from {INSTALL_SCRIPT}")
    if _run(["bash", "-c", INSTALL_COMMAND]) != 0:
        write("error: the gwscli installer failed")
        return None
    return gwscli_path()


def signed_in(gwscli: str) -> bool:
    """True when ``gwscli auth status`` reports a logged-in user.

    gwscli exits 0 even with no user (it just prints "No logged in user found."),
    so the exit status alone is not a sign of being signed in.
    """
    result = subprocess.run([gwscli, "auth", "status"], capture_output=True, text=True)
    return result.returncode == 0 and "Logged in as" in result.stdout


def loopback_port(line: str) -> int | None:
    """The ``127.0.0.1:<port>`` a gwscli auth URL expects its callback on."""
    match = re.search(r"127\.0\.0\.1:(\d+)", urllib.parse.unquote(line))
    return int(match.group(1)) if match else None


def tunnel_line(port: int) -> str:
    """The ssh command to run on the laptop so its browser reaches this machine."""
    return f"ssh -N -L {port}:127.0.0.1:{port} {getpass.getuser()}@{socket.gethostname()}"


def _login(gwscli: str, write: Write) -> int:
    """Run ``gwscli auth login``; when its URL appears, print the tunnel line first."""
    write("Signing in to Google Workspace; gwscli prints a URL to open in a browser.")
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        # Piped or scripted: no tunnel advice needed, gwscli gets the terminal as is.
        return _run([gwscli, "auth", "login"])
    process = subprocess.Popen(
        [gwscli, "auth", "login"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    tunneled = False
    for line in process.stdout:
        write(line.rstrip("\n"))
        if not tunneled:
            port = loopback_port(line)
            if port is not None:
                write("")
                write("Browser on another machine? Run this there first, then open the link:")
                write(f"  {tunnel_line(port)}")
                write("")
                tunneled = True
    return process.wait()


def install(name: str, read: Read = input, write: Write = print) -> int:
    """Run a skill recipe by name; 0 ok, 1 failed, 2 unknown name."""
    recipe = RECIPES.get(name.strip().lower())
    if recipe is None:
        write(f"error: unknown skill {name!r}; available: {', '.join(sorted(RECIPES))}")
        return 2
    return recipe(read, write)


def install_google_workspace(read: Read = input, write: Write = print) -> int:
    gwscli = gwscli_path() or _install_gwscli(write)
    if gwscli is None:
        write("error: gwscli is not available; install it and run this again")
        return 1
    write(f"gwscli: {gwscli}")
    if signed_in(gwscli):
        write("already signed in to Google Workspace")
    else:
        if _login(gwscli, write) != 0:
            write(
                "error: Google sign-in failed. On a headless machine, log in on a laptop with "
                "gwscli and copy ~/.config/gwscli here, then run this again"
            )
            return 1
    skills = config.CONFIG_HOME / "skills"
    if _run([gwscli, "skills", "install", "--dir", str(skills), "--overwrite"]) != 0:
        write("error: gwscli could not install its skill")
        return 1
    write(f"installed the gwscli skill into {skills}")
    write("run `kaltsit restart` to load it")
    return 0


#: ``kaltsit skills install <name>`` names.
RECIPES = {
    "google-workspace": install_google_workspace,
}
