"""Attachment limits from the config folder's ``attachments.json``."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kaltsit.brain.attachment_limits import (
    DEFAULTS,
    AttachmentLimits,
    default_json,
    limits_path,
    load_limits,
)


class TestLoadLimits(unittest.TestCase):
    def file(self, payload) -> Path:
        path = Path(tempfile.mkdtemp()) / "attachments.json"
        path.write_text(payload if isinstance(payload, str) else json.dumps(payload))
        return path

    def test_missing_file_means_defaults(self):
        limits = load_limits(Path(tempfile.mkdtemp()) / "none.json")
        self.assertEqual(limits, AttachmentLimits())
        self.assertEqual(limits.image_max_mb, DEFAULTS["image_max_mb"])

    def test_values_come_from_the_file(self):
        limits = load_limits(
            self.file({"image_max_mb": 2, "max_files": 1, "pdf_max_mb": 5, "pdf_max_chars": 500})
        )
        self.assertEqual((limits.image_max_bytes, limits.max_files), (2 * 1024 * 1024, 1))
        self.assertEqual((limits.pdf_max_bytes, limits.pdf_max_chars), (5 * 1024 * 1024, 500))

    def test_missing_keys_keep_their_defaults(self):
        limits = load_limits(self.file({"image_max_mb": 1}))
        self.assertEqual(limits.image_max_mb, 1)
        self.assertEqual(limits.pdf_max_mb, DEFAULTS["pdf_max_mb"])

    def test_invalid_files_and_values_fall_back_with_a_warning(self):
        with self.assertLogs("kaltsit.brain.attachment_limits", level="WARNING"):
            self.assertEqual(load_limits(self.file("not json")), AttachmentLimits())
        with self.assertLogs("kaltsit.brain.attachment_limits", level="WARNING"):
            self.assertEqual(load_limits(self.file([1, 2, 3])), AttachmentLimits())
        with self.assertLogs("kaltsit.brain.attachment_limits", level="WARNING"):
            limits = load_limits(
                self.file({"image_max_mb": "huge", "max_files": -1, "pdf_max_chars": True})
            )
        self.assertEqual(limits, AttachmentLimits())

    def test_the_path_is_in_the_config_folder(self):
        with mock.patch("kaltsit.config.CONFIG_HOME", Path("/tmp/x")):
            self.assertEqual(limits_path(), Path("/tmp/x/attachments.json"))

    def test_default_json_holds_every_key(self):
        self.assertEqual(json.loads(default_json()), DEFAULTS)


if __name__ == "__main__":
    unittest.main()
