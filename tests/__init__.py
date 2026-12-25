"""Test package bootstrap.

Puts ``src/`` on ``sys.path`` so tests can import ``kaltsit`` without an editable
install (``make test`` runs them with ``python -m unittest``), and points ``HOME``
at an empty temp folder first, so no test reads or writes the real
``~/.config/kaltsit`` or ``~/.local/share/kaltsit``.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ["HOME"] = tempfile.mkdtemp(prefix="kaltsit-test-home-")

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
