"""``run_command``: Kal'tsit runs a shell command on this machine.

``COMMAND_APPROVAL`` decides: ``auto`` runs it, ``ask`` needs a yes first. Who is
asked depends on where the turn came from, so each front end installs its own
approver for the turn (:func:`with_approver`): the terminal chat asks y/N, Discord
text asks in its channel. Turns without one (Discord voice, the console's ``/call``)
fall back to ``remote_approver``, which the Discord gateway sets to "ask the
approver in a DM"; in a process without it (the console) the command is refused.
"""

from __future__ import annotations

import contextvars
import logging
import os
import signal
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from kaltsit.utils.env import clean_env

log = logging.getLogger(__name__)

#: Takes the command, returns True to run it. May block while a human decides.
Approver = Callable[[str], bool]

_approver: contextvars.ContextVar[Approver | None] = contextvars.ContextVar(
    "command_approver", default=None
)

#: Head and tail are kept when output is longer, since errors land at the end.
OUTPUT_CHARS = 4000


def with_approver(approver: Approver, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call ``func`` with ``approver`` deciding any command it runs."""
    token = _approver.set(approver)
    try:
        return func(*args, **kwargs)
    finally:
        _approver.reset(token)


class ShellRunner:
    def __init__(self, approval: str, timeout: float, cwd: Path | None = None) -> None:
        self.approval = approval
        self.timeout = timeout
        self.cwd = cwd or Path.home()
        self.remote_approver: Approver | None = None

    def run(self, command: str) -> str:
        command = command.strip()
        if not command:
            return "error: run_command needs a command"
        if self.approval != "auto":
            approver = _approver.get() or self.remote_approver
            if approver is None:
                log.warning("command refused (no one to approve it): %r", command[:200])
                return "denied: nobody is available to approve commands right now"
            if not approver(command):
                log.info("command denied: %r", command[:200])
                return "denied: the user did not approve this command"
        log.info("command run (%s): %r", self.approval, command[:200])
        return self._execute(command)

    def _execute(self, command: str) -> str:
        proc = subprocess.Popen(
            ["/bin/bash", "-c", command],
            cwd=self.cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            start_new_session=True,  # its own process group, so a timeout kills children too
            env=clean_env(),  # system tools must not load the frozen bundle's libraries
        )
        try:
            output, _ = proc.communicate(timeout=self.timeout)
            status = f"exit {proc.returncode}"
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            output, _ = proc.communicate()
            status = f"killed after {self.timeout:g}s timeout"
        log.info("command %s, %d chars of output", status, len(output))
        return f"{status}\n{_clip(output)}".rstrip()


def _clip(text: str) -> str:
    if len(text) <= OUTPUT_CHARS:
        return text
    half = OUTPUT_CHARS // 2
    return f"{text[:half]}\n…[{len(text) - OUTPUT_CHARS} chars cut]…\n{text[-half:]}"
