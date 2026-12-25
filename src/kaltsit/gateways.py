"""Background gateways: ``kaltsit gateway [<name> start|stop]``.

``start`` launches ``kaltsit gateway <name> run`` as a detached process and
records its pid in the state folder; ``stop`` sends it SIGTERM, the same clean
shutdown as Ctrl+C; ``restart`` does both, keeping the flags it was started with.
Kal'tsit manages these itself, so no systemd is needed.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from kaltsit.config import STATE_HOME

#: Gateways that run in the background, beside the console.
GATEWAYS = ("discord",)
#: How long ``start`` watches the new process before calling it started.
STARTUP_CHECK = 3.0
#: How long ``stop`` waits for a clean exit before killing it.
STOP_TIMEOUT = 15.0


def pid_file(name: str) -> Path:
    return STATE_HOME / f"{name}.pid"


def running(name: str) -> int | None:
    """The gateway's pid if it is alive; a stale pid file is removed."""
    path = pid_file(name)
    try:
        pid = int(path.read_text().strip())
    except (OSError, ValueError):
        return None
    if _is_gateway(pid, name):
        return pid
    path.unlink(missing_ok=True)
    return None


def status_lines() -> list[str]:
    lines = []
    for name in GATEWAYS:
        pid = running(name)
        state = f"running (pid {pid})" if pid else "stopped"
        lines.append(f"{name:<10}{state}")
    return lines


def start(name: str, flags: list[str]) -> tuple[bool, str]:
    """Launch the gateway in the background; ``flags`` are passed on (``--engine``…)."""
    pid = running(name)
    if pid:
        return True, f"{name} gateway is already running (pid {pid})"
    # A PyInstaller binary would otherwise hand its unpack folder to the child,
    # and that folder is deleted as soon as this process exits.
    env = {**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"}
    process = subprocess.Popen(
        [*self_command(), *flags, "gateway", name, "run"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        env=env,
    )
    STATE_HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
    pid_file(name).write_text(f"{process.pid}\n")
    try:
        code = process.wait(timeout=STARTUP_CHECK)
    except subprocess.TimeoutExpired:
        return True, f"{name} gateway started (pid {process.pid}); `kaltsit logs -f` to watch it"
    pid_file(name).unlink(missing_ok=True)
    return False, f"{name} gateway exited at startup (code {code}); see `kaltsit logs`"


def restart(name: str) -> tuple[bool, str]:
    """Stop the gateway and start it again with the flags it was started with."""
    pid = running(name)
    flags = _start_flags(pid) if pid else []
    ok, message = stop(name)
    if not ok:
        return ok, message
    ok, message = start(name, flags)
    return ok, message.replace("started", "restarted", 1)


def stop(name: str) -> tuple[bool, str]:
    pid = running(name)
    if not pid:
        return True, f"{name} gateway is not running"
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + STOP_TIMEOUT
    while time.monotonic() < deadline:
        if not alive(pid):
            pid_file(name).unlink(missing_ok=True)
            return True, f"{name} gateway stopped"
        time.sleep(0.2)
    os.kill(pid, signal.SIGKILL)
    pid_file(name).unlink(missing_ok=True)
    return False, f"{name} gateway did not stop in {STOP_TIMEOUT:.0f} s; killed it"


def _start_flags(pid: int) -> list[str]:
    """The ``--engine``/``--config``/``-v`` flags in a running gateway's command line."""
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
    except (OSError, UnicodeDecodeError):
        return []
    flags: list[str] = []
    for index, arg in enumerate(args):
        if arg == "gateway":
            break
        if arg in ("--engine", "--config") and index + 1 < len(args):
            flags += [arg, args[index + 1]]
        elif arg in ("-v", "--verbose"):
            flags.append(arg)
    return flags


def self_command() -> list[str]:
    """How to run this same Kal'tsit again: the binary, or ``python -m kaltsit``."""
    if getattr(sys, "frozen", False):
        return [sys.executable]
    return [sys.executable, "-m", "kaltsit"]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A finished child of this process lingers as a zombie until reaped.
    try:
        state = Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0]
    except (OSError, IndexError):
        return True
    return state != "Z"


def _is_gateway(pid: int, name: str) -> bool:
    """Alive and really ours: a recycled pid must never be signalled."""
    if not alive(pid):
        return False
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    return b"gateway" in args and name.encode() in args and b"run" in args
