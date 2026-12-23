"""Shared sqlite FTS5 helper for the topic and fact stores."""

from __future__ import annotations

import re

_WORD = re.compile(r"\w+", re.UNICODE)


def match_query(text: str) -> str:
    """FTS5 MATCH from free text: quoted words OR'd, so punctuation cannot error."""
    words = _WORD.findall(text or "")
    return " OR ".join(f'"{word}"' for word in words)
