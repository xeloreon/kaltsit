"""Topic index: what we discussed, searchable by keyword (sqlite FTS5)."""

from __future__ import annotations

import logging
import re
import sqlite3
from pathlib import Path

log = logging.getLogger(__name__)

_WORD = re.compile(r"\w+", re.UNICODE)


def match_query(text: str) -> str:
    """FTS5 MATCH from free text: quoted words OR'd, so punctuation cannot error."""
    words = _WORD.findall(text or "")
    return " OR ".join(f'"{word}"' for word in words)


class TopicStore:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as db:
            db.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS topics USING fts5("
                "title, summary, t0 UNINDEXED, t1 UNINDEXED)"
            )

    def add(self, title: str, summary: str) -> int:
        with sqlite3.connect(self.path) as db:
            cursor = db.execute(
                "INSERT INTO topics(title, summary) VALUES (?, ?)", (title, summary)
            )
            return int(cursor.lastrowid or 0)

    def search(self, text: str, limit: int = 2) -> list[dict[str, object]]:
        query = match_query(text)
        if not query:
            return []
        with sqlite3.connect(self.path) as db:
            rows = db.execute(
                "SELECT rowid, title, summary FROM topics WHERE topics MATCH ? "
                "ORDER BY bm25(topics) LIMIT ?",
                (query, limit),
            ).fetchall()
        hits = [{"id": row[0], "title": row[1], "summary": row[2]} for row in rows]
        log.debug("topics match %r -> %d hit(s): %s", query, len(hits), [h["title"] for h in hits])
        return hits

    def get(self, topic_id: int) -> dict[str, object] | None:
        with sqlite3.connect(self.path) as db:
            row = db.execute(
                "SELECT rowid, title, summary FROM topics WHERE rowid = ?", (topic_id,)
            ).fetchone()
        return {"id": row[0], "title": row[1], "summary": row[2]} if row else None

    def update(self, topic_id: int, title: str, summary: str) -> bool:
        """Rewrite an existing topic; False when the id is unknown."""
        with sqlite3.connect(self.path) as db:
            cursor = db.execute(
                "UPDATE topics SET title = ?, summary = ? WHERE rowid = ?",
                (title, summary, topic_id),
            )
        return cursor.rowcount > 0

    def count(self) -> int:
        with sqlite3.connect(self.path) as db:
            return int(db.execute("SELECT count(*) FROM topics").fetchone()[0])
