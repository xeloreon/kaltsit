"""``kaltsit logs``: print the tail of the log file, or follow it live."""

from __future__ import annotations

import os
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path

TAIL_LINES = 100


def tail(path: Path, write: Callable[[str], object], lines: int = TAIL_LINES) -> None:
    """Write the last ``lines`` lines of ``path``."""
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in deque(handle, maxlen=lines):
            write(line)


def follow(
    path: Path,
    write: Callable[[str], object],
    sleep: Callable[[float], object] = time.sleep,
) -> None:
    """Write the tail, then every new line until Ctrl+C.

    When the log rotates the file at ``path`` is replaced; reopen it and carry on
    from its first line, so nothing written after the rotation is missed.
    """
    tail(path, write)
    handle = path.open(encoding="utf-8", errors="replace")
    handle.seek(0, os.SEEK_END)
    try:
        while True:
            line = handle.readline()
            if line:
                write(line)
                continue
            if _rotated(path, handle.fileno()):
                handle.close()
                handle = path.open(encoding="utf-8", errors="replace")
                continue
            sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        handle.close()


def _rotated(path: Path, fd: int) -> bool:
    try:
        return path.stat().st_ino != os.fstat(fd).st_ino
    except FileNotFoundError:
        return False
