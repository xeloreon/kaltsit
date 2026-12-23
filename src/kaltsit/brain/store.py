"""Append-only turn log: one continuous memory, no sessions.

One JSON object per line, so a crash can never corrupt earlier turns and a later
reader can page through the file. Writing is best-effort: a full disk or a bad
path must not end a conversation, so failures are logged rather than raised.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

log = logging.getLogger(__name__)


def _record(role: str, text: str) -> str:
    """One JSONL line for a turn."""
    return json.dumps(
        {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "role": role, "text": text},
        ensure_ascii=False,
    )


class TurnStore:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def append(self, role: str, text: str) -> None:
        """Append one turn. Never raises."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(_record(role, text) + "\n")
        except OSError as exc:
            log.warning("could not append to %s: %s", self.path, exc)

    def load(self) -> list[tuple[str, str]]:
        """Every complete turn in the active file, oldest first."""
        return self._pairs()

    def tail(self, *, max_turns: int = 8) -> list[tuple[str, str]]:
        """Last ``(user, assistant)`` pairs, newest kept, for reloading at startup.

        Unpaired or malformed lines are skipped; a corrupt tail degrades to fewer
        turns rather than failing to start.
        """
        turns = self._pairs()
        return turns[-max(1, max_turns) :]

    def summary(self) -> str | None:
        """The running summary paragraph, if one has been folded yet."""
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return None
        for line in reversed(lines):
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if record.get("role") == "summary":
                return str(record.get("text") or "") or None
        return None

    def archive(self, turns: list[tuple[str, str]], *, summary: str | None = None) -> None:
        """Append turns, and the superseded summary, to ``memory-archive.jsonl``."""
        target = self.path.with_name("memory-archive.jsonl")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as handle:
                if summary:
                    handle.write(_record("summary", summary) + "\n")
                for user, reply in turns:
                    handle.write(_record("user", user) + "\n")
                    handle.write(_record("assistant", reply) + "\n")
        except OSError as exc:
            log.warning("could not archive to %s: %s", target, exc)

    def replace(self, turns: list[tuple[str, str]], *, summary: str | None = None) -> None:
        """Rewrite the active file to the summary paragraph plus exactly ``turns``."""
        body = (_record("summary", summary) + "\n") if summary else ""
        body += "".join(
            _record("user", user) + "\n" + _record("assistant", reply) + "\n"
            for user, reply in turns
        )
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(body, encoding="utf-8")
        except OSError as exc:
            log.warning("could not rewrite %s: %s", self.path, exc)

    def stats(self) -> dict[str, int]:
        """Sizes of the active file and its archive, for ``--memory-stats``."""
        turns = self.load()
        try:
            file_chars = len(self.path.read_text(encoding="utf-8"))
        except OSError:
            file_chars = 0
        archive = self.path.with_name("memory-archive.jsonl")
        try:
            archive_bytes = archive.stat().st_size
        except OSError:
            archive_bytes = 0
        return {
            "turns": len(turns),
            "message_chars": sum(len(user) + len(reply) for user, reply in turns),
            "summary_chars": len(self.summary() or ""),
            "file_bytes": self.path.stat().st_size if self.path.exists() else 0,
            "file_chars": file_chars,
            "archive_bytes": archive_bytes,
        }

    def _pairs(self) -> list[tuple[str, str]]:
        try:
            raw_lines = self.path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []

        turns: list[tuple[str, str]] = []
        pending: str | None = None
        for line in raw_lines:
            try:
                record = json.loads(line)
                role, text = record["role"], record["text"]
            except (ValueError, KeyError, TypeError):
                continue
            if role == "user":
                pending = text
            elif role == "assistant" and pending is not None:
                turns.append((pending, text))
                pending = None
        return turns
