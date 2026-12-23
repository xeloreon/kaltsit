"""Test package bootstrap.

Puts ``src/`` on ``sys.path`` so tests can import ``kaltsit`` without an editable
install (``make test`` runs them with ``python -m unittest``).
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
