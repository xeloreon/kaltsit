"""Every running Kal'tsit, and ``kaltsit restart``.

A console records its pid in ``consoles/`` under the state folder while it is
open. ``restart`` restarts the running gateways and sends each console SIGUSR1;
the console then replaces itself with a fresh Kal'tsit in its own terminal (see
``Console.request_restart``), so a changed ``.env`` or a new version takes effect.
"""

from __future__ import annotations

import os
import signal
import sys
from pathlib import Path

from kaltsit import gateways
from kaltsit.config import STATE_HOME

#: What a console listens for to restart itself.
RESTART_SIGNAL = signal.SIGUSR1


def consoles_dir() -> Path:
    return STATE_HOME / "consoles"


def register_console() -> Path:
    """Record this process as an open console; only call it once SIGUSR1 is handled.

    SIGUSR1 kills a process that has no handler, so registering any earlier would
    let a ``restart`` close the console instead.
    """
    folder = consoles_dir()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / str(os.getpid())
    path.touch()
    return path


def open_consoles() -> list[int]:
    """Pids of the open consoles; entries of consoles that are gone are removed."""
    folder = consoles_dir()
    if not folder.is_dir():
        return []
    pids = []
    for entry in folder.iterdir():
        try:
            pid = int(entry.name)
        except ValueError:
            continue
        if _is_console(pid):
            pids.append(pid)
        else:
            entry.unlink(missing_ok=True)
    return sorted(pids)


def restart_all() -> list[str]:
    """Restart the running gateways and every open console; one line per outcome."""
    lines = []
    for name in gateways.GATEWAYS:
        if gateways.running(name):
            lines.append(gateways.restart(name)[1])
    consoles = open_consoles()
    for pid in consoles:
        os.kill(pid, RESTART_SIGNAL)
    if consoles:
        noun = "console" if len(consoles) == 1 else "consoles"
        lines.append(f"{len(consoles)} open {noun} restarting (after any reply in progress)")
    return lines or ["nothing is running"]


def _is_console(pid: int) -> bool:
    """Alive, a Kal'tsit, and not a gateway: a recycled pid must never be signalled."""
    if pid == os.getpid() or not gateways.alive(pid):
        return False
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    is_kaltsit = any(arg == b"kaltsit" or arg.endswith(b"/kaltsit") for arg in args)
    # The same binary as this one, even if it was renamed or copied elsewhere.
    if getattr(sys, "frozen", False) and args[0] == sys.executable.encode():
        is_kaltsit = True
    return is_kaltsit and b"gateway" not in args
