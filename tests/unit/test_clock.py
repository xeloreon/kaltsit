"""The current_time tool: date and time in an IANA timezone."""

from __future__ import annotations

import unittest
from datetime import UTC, datetime

from kaltsit.brain.clock import Clock

FIXED = datetime(2026, 12, 27, 2, 30, tzinfo=UTC)  # a Sunday


def clock(default: str = "") -> Clock:
    return Clock(default, now=lambda: FIXED)


class TestClock(unittest.TestCase):
    def test_a_timezone_from_the_input(self):
        text = clock().at("Asia/Jakarta")
        self.assertIn("Sunday, 27 December 2026 09:30", text)
        self.assertIn("Asia/Jakarta", text)
        self.assertIn("UTC+07:00", text)

    def test_the_input_wins_over_the_default(self):
        text = clock("Asia/Jakarta").at("UTC")
        self.assertIn("02:30", text)
        self.assertIn("UTC (UTC+00:00)", text)

    def test_without_an_input_the_default_timezone_applies(self):
        self.assertIn("09:30 Asia/Jakarta", clock("Asia/Jakarta").at())

    def test_without_either_the_machine_local_time(self):
        text = clock().at()
        self.assertRegex(text, r"\d{2}:\d{2}")
        self.assertIn("UTC", text)

    def test_an_unknown_timezone_is_an_error_text(self):
        text = clock().at("Mars/Olympus")
        self.assertTrue(text.startswith("error:"), text)
        self.assertIn("Mars/Olympus", text)
        self.assertIn("Asia/Jakarta", text)


if __name__ == "__main__":
    unittest.main()
