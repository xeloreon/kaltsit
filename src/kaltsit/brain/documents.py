"""PDF attachments: extracted to text, since the brain takes text, not PDF files.

A front end hands the agent :class:`Document` objects (name + extracted text);
the agent sends that text in the user message. History keeps only a
``[pdf: name]`` placeholder, like images.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from kaltsit.brain.attachment_limits import load_limits
from kaltsit.utils.errors import KaltsitError

#: From ~/.config/kaltsit/attachments.json (read at startup); bigger files are refused.
_LIMITS = load_limits()
MAX_PDF_BYTES = _LIMITS.pdf_max_bytes
#: Extracted text kept per PDF; longer documents are cut with a marker.
MAX_DOCUMENT_CHARS = _LIMITS.pdf_max_chars


@dataclass(frozen=True)
class Document:
    name: str
    text: str


def is_pdf_name(name: str) -> bool:
    """True for a ``.pdf`` filename."""
    return Path(name).suffix.lower() == ".pdf"


def pdf_from_bytes(name: str, data: bytes) -> Document:
    """Extract the text of a PDF from memory; a scan with no text layer is an error."""
    if not is_pdf_name(name):
        raise KaltsitError(f"{name} is not a PDF")
    if not data:
        raise KaltsitError(f"{name} is empty")
    if len(data) > MAX_PDF_BYTES:
        raise KaltsitError(f"{name} is larger than {MAX_PDF_BYTES // (1024 * 1024)} MB")
    from pypdf import PdfReader  # pyright: ignore[reportMissingImports]

    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except Exception as exc:  # pypdf raises many exception types
        raise KaltsitError(f"cannot read PDF {name}: {exc}") from exc
    parts = [f"--- page {number} ---\n{body}" for number, body in enumerate(pages, 1) if body]
    text = "\n\n".join(parts)
    if not text:
        raise KaltsitError(f"no text found in {name} (is it a scanned PDF?)")
    if len(text) > MAX_DOCUMENT_CHARS:
        text = text[:MAX_DOCUMENT_CHARS] + "\n[... truncated]"
    return Document(name=Path(name).name, text=text)


def load_pdf(path: Path) -> Document:
    """Read and extract a PDF file from disk."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise KaltsitError(f"no PDF at {path}")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise KaltsitError(f"cannot read {path}: {exc}") from exc
    return pdf_from_bytes(path.name, data)


def document_block(document: Document) -> str:
    """The text block sent to the model for one PDF."""
    return f"[PDF: {document.name}]\n{document.text}"


def with_documents(text: str, documents: Sequence[Document]) -> str:
    """The user message text with the PDFs' text appended after it."""
    blocks = [text.strip()] if text.strip() else []
    blocks.extend(document_block(document) for document in documents)
    return "\n\n".join(blocks)


def placeholder_mark(document: Document) -> str:
    """The history note for one PDF."""
    return f"[pdf: {document.name}]"
