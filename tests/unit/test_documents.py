"""PDF attachments: text extraction, size limits, message blocks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kaltsit.brain import documents
from kaltsit.brain.documents import (
    Document,
    is_pdf_name,
    load_pdf,
    pdf_from_bytes,
    placeholder_mark,
    with_documents,
)
from kaltsit.utils.errors import KaltsitError


def make_pdf(*pages: str) -> bytes:
    """A valid PDF with one Helvetica page per text (empty text gives a blank page)."""
    objects: list[bytes] = [b"<< /Type /Catalog /Pages 2 0 R >>"]
    page_ids = [3 + 2 * i for i in range(len(pages))]
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    font_id = 3 + 2 * len(pages)
    for pid, text in zip(page_ids, pages, strict=True):
        page = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] "
            f"/Contents {pid + 1} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>"
        )
        stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode()
        content = b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream
        content += b"\nendstream"
        objects.append(page.encode())
        objects.append(content)
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode() + b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(out)


class TestExtract(unittest.TestCase):
    def test_reads_the_text_of_each_page(self):
        document = pdf_from_bytes("report.pdf", make_pdf("Hello PDF", "Page two"))
        self.assertEqual(document.name, "report.pdf")
        self.assertEqual(document.text, "--- page 1 ---\nHello PDF\n\n--- page 2 ---\nPage two")

    def test_a_pdf_without_text_is_an_error(self):
        with self.assertRaises(KaltsitError) as caught:
            pdf_from_bytes("scan.pdf", make_pdf(""))
        self.assertIn("no text found", str(caught.exception))

    def test_broken_and_wrong_files_are_errors(self):
        with self.assertRaises(KaltsitError):
            pdf_from_bytes("notes.txt", b"%PDF")
        with self.assertRaises(KaltsitError):
            pdf_from_bytes("empty.pdf", b"")
        with self.assertRaises(KaltsitError) as caught:
            pdf_from_bytes("broken.pdf", b"%PDF-1.4 not really")
        self.assertIn("cannot read PDF", str(caught.exception))

    def test_size_limit(self):
        with mock.patch.object(documents, "MAX_PDF_BYTES", 10):
            with self.assertRaises(KaltsitError) as caught:
                pdf_from_bytes("big.pdf", make_pdf("Hello PDF"))
        self.assertIn("larger than", str(caught.exception))

    def test_long_documents_are_truncated(self):
        with mock.patch.object(documents, "MAX_DOCUMENT_CHARS", 30):
            document = pdf_from_bytes("long.pdf", make_pdf("Hello PDF world, more text here"))
        self.assertTrue(document.text.endswith("[... truncated]"))
        self.assertLess(len(document.text), 60)

    def test_load_pdf_from_disk(self):
        path = Path(tempfile.mkdtemp()) / "Report.PDF"
        path.write_bytes(make_pdf("Hi"))
        self.assertTrue(is_pdf_name(path.name))
        document = load_pdf(path)
        self.assertEqual(document.name, "Report.PDF")
        self.assertIn("Hi", document.text)
        with self.assertRaises(KaltsitError):
            load_pdf(path.parent / "none.pdf")


class TestMessage(unittest.TestCase):
    def test_text_and_pdfs_are_joined(self):
        doc = Document("a.pdf", "--- page 1 ---\nbody")
        message = with_documents("summarize", [doc])
        self.assertEqual(message, "summarize\n\n[PDF: a.pdf]\n--- page 1 ---\nbody")

    def test_a_pdf_alone_is_the_message(self):
        doc = Document("a.pdf", "body")
        self.assertEqual(with_documents("  ", [doc]), "[PDF: a.pdf]\nbody")

    def test_placeholder_mark(self):
        self.assertEqual(placeholder_mark(Document("a.pdf", "")), "[pdf: a.pdf]")


if __name__ == "__main__":
    unittest.main()
