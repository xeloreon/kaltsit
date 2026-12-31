"""Limits for chat attachments, read from ``~/.config/kaltsit/attachments.json``.

The file is optional: missing → defaults below, unreadable/invalid → defaults with
a warning. Values are read once at process start, like ``.env``; changes take
effect after ``kaltsit restart``. Keys are megabytes (``image_max_mb``,
``pdf_max_mb``), the combined per-turn file cap (``max_files``) and characters of
extracted PDF text (``pdf_max_chars``).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from kaltsit import config

log = logging.getLogger(__name__)

#: Defaults, also the keys ``attachments.json`` may set.
DEFAULTS: dict[str, int] = {
    "image_max_mb": 8,
    "pdf_max_mb": 16,
    "pdf_max_chars": 100_000,
    # Images and PDFs together.
    "max_files": 4,
}


@dataclass(frozen=True)
class AttachmentLimits:
    image_max_mb: int = DEFAULTS["image_max_mb"]
    pdf_max_mb: int = DEFAULTS["pdf_max_mb"]
    pdf_max_chars: int = DEFAULTS["pdf_max_chars"]
    max_files: int = DEFAULTS["max_files"]

    @property
    def image_max_bytes(self) -> int:
        return self.image_max_mb * 1024 * 1024

    @property
    def pdf_max_bytes(self) -> int:
        return self.pdf_max_mb * 1024 * 1024


def limits_path() -> Path:
    """The file to read: ``attachments.json`` in the Kal'tsit config folder."""
    return config.CONFIG_HOME / "attachments.json"


def default_json() -> str:
    """The template ``attachments.json`` written on first run."""
    return json.dumps(DEFAULTS, indent=2) + "\n"


def load_limits(path: Path | None = None) -> AttachmentLimits:
    """Read the limits; a missing file is fine, a broken one falls back to defaults."""
    path = path or limits_path()
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return AttachmentLimits()
    except OSError as exc:
        log.warning("cannot read %s: %s; using attachment defaults", path, exc)
        return AttachmentLimits()
    try:
        data = json.loads(raw)
    except ValueError as exc:
        log.warning("%s is not valid JSON: %s; using attachment defaults", path, exc)
        return AttachmentLimits()
    if not isinstance(data, dict):
        log.warning("%s should hold a JSON object; using attachment defaults", path)
        return AttachmentLimits()
    values: dict[str, int] = {}
    for key, default in DEFAULTS.items():
        value = data.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            log.warning(
                "%s: %s should be a non-negative whole number; using %s", path, key, default
            )
            value = default
        values[key] = value
    return AttachmentLimits(**values)


#: Combined images + PDFs one turn may attach (read once at startup, like the rest).
MAX_FILES = load_limits().max_files
