"""Image attachments: loading, content parts, history placeholders."""

from __future__ import annotations

import base64
import tempfile
import unittest
from pathlib import Path

from kaltsit.brain import images
from kaltsit.brain.images import (
    Image,
    content_with_images,
    image_from_bytes,
    load_image,
    placeholder,
)
from kaltsit.utils.errors import KaltsitError

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 20


class TestLoad(unittest.TestCase):
    def test_loads_a_png_from_disk(self):
        path = Path(tempfile.mkdtemp()) / "cat.png"
        path.write_bytes(PNG)
        image = load_image(path)
        self.assertEqual((image.name, image.media_type, image.data), ("cat.png", "image/png", PNG))

    def test_jpeg_spellings_and_path_expansion(self):
        self.assertEqual(image_from_bytes("a.JPG", PNG).media_type, "image/jpeg")
        self.assertEqual(image_from_bytes("a.jpeg", PNG).name, "a.jpeg")

    def test_rejects_non_images(self):
        with self.assertRaises(KaltsitError):
            image_from_bytes("notes.txt", b"hi")

    def test_rejects_oversized_and_empty(self):
        with self.assertRaises(KaltsitError):
            image_from_bytes("big.png", b"x" * (images.MAX_IMAGE_BYTES + 1))
        with self.assertRaises(KaltsitError):
            image_from_bytes("empty.png", b"")

    def test_missing_file(self):
        with self.assertRaises(KaltsitError):
            load_image(Path(tempfile.mkdtemp()) / "none.png")


class TestContent(unittest.TestCase):
    def test_parts_carry_a_data_url(self):
        parts = content_with_images("what is this?", [Image("cat.png", "image/png", PNG)])
        self.assertEqual(parts[0], {"type": "text", "text": "what is this?"})
        self.assertEqual(parts[1]["type"], "image_url")
        url = parts[1]["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/png;base64,"))
        self.assertEqual(base64.b64decode(url.split(",", 1)[1]), PNG)

    def test_no_text_gets_a_default_prompt(self):
        parts = content_with_images("  ", [Image("cat.png", "image/png", PNG)])
        self.assertEqual(parts[0]["text"], images.DEFAULT_PROMPT)

    def test_placeholder_names_the_images(self):
        pic = Image("cat.png", "image/png", PNG)
        self.assertEqual(placeholder("look", [pic]), "look\n[image: cat.png]")
        self.assertEqual(placeholder("", [pic]), "[image: cat.png]")


if __name__ == "__main__":
    unittest.main()
