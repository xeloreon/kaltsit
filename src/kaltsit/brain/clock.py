"""The ``current_time`` tool: the date and time in a chosen timezone.

The timezone comes from the tool input (an IANA name such as ``Asia/Jakarta``);
with none, the ``TIMEZONE`` setting; with neither, the machine's local time.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


class Clock:
    """Current date and time; ``default`` is the IANA zone used when none is passed."""

    def __init__(self, default: str = "", now: Callable[[], datetime] | None = None) -> None:
        self.default = default.strip()
        self._now = now or (lambda: datetime.now(UTC))

    def at(self, timezone_name: str = "") -> str:
        """The date and time in ``timezone_name`` (or the default), as one line."""
        name = (timezone_name or "").strip() or self.default
        if name:
            try:
                zone = ZoneInfo(name)
            except (ZoneInfoNotFoundError, ValueError):
                return (
                    f"error: unknown timezone {name!r}; use an IANA name such as "
                    "Asia/Jakarta, America/New_York or UTC"
                )
            stamp = self._now().astimezone(zone)
            label = name
        else:
            stamp = self._now().astimezone()
            label = stamp.tzname() or "local"
        offset = stamp.strftime("%z") or "+0000"
        return f"{stamp.strftime('%A, %d %B %Y %H:%M')} {label} (UTC{offset[:3]}:{offset[3:]})"
