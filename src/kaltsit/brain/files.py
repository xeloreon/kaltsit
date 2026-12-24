"""Read-only file tools: list a folder, read a file, search for text.

Everything stays inside ``FILES_ROOTS``. Hidden files and folders (``.ssh``,
``.env``, ``.config``, …) and key files are refused even inside a root, and paths
are resolved first, so a symlink cannot lead out. No approval is needed because
nothing here writes.
"""

from __future__ import annotations

import fnmatch
import os
import time
from pathlib import Path

#: A read returns at most this much; the reply says where to continue.
READ_CHARS = 6000
LIST_ENTRIES = 200
SEARCH_HITS = 30
SEARCH_SECONDS = 10.0
SEARCH_MAX_FILE_BYTES = 1_000_000
SKIP_DIRS = {"node_modules", "__pycache__", "site-packages", "venv"}
KEY_FILES = ("*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_ed25519*", "id_ecdsa*")


class FileReader:
    def __init__(self, roots: list[Path]) -> None:
        self.roots = [root.expanduser().resolve() for root in roots]

    # -- access ---------------------------------------------------------------
    def resolve(self, raw: str) -> Path:
        """The real path for ``raw``, or ValueError naming why it is refused."""
        text = (raw or "").strip()
        path = Path(text).expanduser() if text else self.roots[0]
        if not path.is_absolute():
            path = self.roots[0] / path
        path = path.resolve()
        root = next((r for r in self.roots if path.is_relative_to(r)), None)
        if root is None:
            roots = ", ".join(str(r) for r in self.roots)
            raise ValueError(f"{path} is outside the readable folders ({roots})")
        if _blocked(path.relative_to(root)):
            raise ValueError(f"{path} is hidden or a key file; not readable")
        if not path.exists():
            raise ValueError(f"{path} does not exist")
        return path

    # -- tools ----------------------------------------------------------------
    def list(self, raw: str) -> str:
        folder = self.resolve(raw)
        if not folder.is_dir():
            raise ValueError(f"{folder} is a file; use read_file")
        entries = sorted(
            (e for e in folder.iterdir() if not _blocked(Path(e.name))),
            key=lambda e: (not e.is_dir(), e.name.lower()),
        )
        lines = [_entry(e) for e in entries[:LIST_ENTRIES]]
        if len(entries) > LIST_ENTRIES:
            lines.append(f"…and {len(entries) - LIST_ENTRIES} more")
        return f"{folder}\n" + ("\n".join(lines) if lines else "(empty)")

    def read(self, raw: str, start_line: int = 1) -> str:
        path = self.resolve(raw)
        if path.is_dir():
            raise ValueError(f"{path} is a folder; use list_files")
        data = path.read_bytes()
        if b"\0" in data[:8192]:
            raise ValueError(f"{path} is a binary file")
        lines = data.decode("utf-8", errors="replace").splitlines()
        start = max(start_line, 1)
        out: list[str] = []
        used = 0
        for number in range(start, len(lines) + 1):
            line = f"{number}|{lines[number - 1]}"
            if used + len(line) > READ_CHARS and out:
                out.append(f"…[truncated; continue with start_line={number}]")
                break
            out.append(line)
            used += len(line) + 1
        header = f"{path} ({len(lines)} lines)"
        return header + "\n" + ("\n".join(out) if out else "(no lines there)")

    def search(self, query: str, raw: str = "") -> str:
        needle = (query or "").strip().lower()
        if not needle:
            raise ValueError("search_files needs a query")
        top = self.resolve(raw)
        hits: list[str] = []
        deadline = time.monotonic() + SEARCH_SECONDS
        stopped = ""
        for path in _walk(top):
            if len(hits) >= SEARCH_HITS:
                stopped = f"first {SEARCH_HITS} hits shown"
                break
            if time.monotonic() > deadline:
                stopped = f"stopped after {SEARCH_SECONDS:g}s; narrow the path"
                break
            if needle in path.name.lower():
                hits.append(f"{path} (name matches)")
            hits.extend(_grep(path, needle, SEARCH_HITS - len(hits)))
        if not hits:
            if stopped:
                return f"no matches for {query!r} yet under {top}; {stopped}"
            return f"no matches for {query!r} under {top}"
        return "\n".join(hits[:SEARCH_HITS]) + (f"\n…{stopped}" if stopped else "")


def _blocked(relative: Path) -> bool:
    parts = relative.parts
    if any(part.startswith(".") for part in parts):
        return True
    return bool(parts) and any(fnmatch.fnmatch(parts[-1], pat) for pat in KEY_FILES)


def _entry(path: Path) -> str:
    if path.is_dir():
        return f"{path.name}/"
    try:
        return f"{path.name}  ({path.stat().st_size} bytes)"
    except OSError:
        return path.name


def _walk(top: Path):
    if top.is_file():
        yield top
        return
    for folder, dirs, files in os.walk(top):
        dirs[:] = sorted(d for d in dirs if not _blocked(Path(d)) and d not in SKIP_DIRS)
        for name in sorted(files):
            if not _blocked(Path(name)):
                yield Path(folder) / name


def _grep(path: Path, needle: str, limit: int) -> list[str]:
    try:
        if path.stat().st_size > SEARCH_MAX_FILE_BYTES:
            return []
        data = path.read_bytes()
    except OSError:
        return []
    if b"\0" in data[:8192]:
        return []
    hits = []
    for number, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
        if needle in line.lower():
            hits.append(f"{path}:{number}: {line.strip()[:160]}")
            if len(hits) >= limit:
                break
    return hits
