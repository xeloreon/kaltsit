"""Images attached to a chat turn.

A front end (Discord attachment, console ``/attach``) hands the agent
:class:`Image` objects; the agent sends them as OpenAI-style multimodal content
parts on that turn's user message. History keeps only a ``[image: name]``
placeholder — the bytes are not stored or re-sent on later turns.
"""

from __future__ import annotations

import base64
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kaltsit.brain.attachment_limits import load_limits
from kaltsit.utils.errors import KaltsitError

#: Suffix -> media type for the formats the models accept.
MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
#: Sent when a turn has images and no text.
DEFAULT_PROMPT = "See the attached image."
#: From ~/.config/kaltsit/attachments.json (read at startup); bigger files are refused.
MAX_IMAGE_BYTES = load_limits().image_max_bytes


@dataclass(frozen=True)
class Image:
    name: str
    media_type: str
    data: bytes


def media_type_for(filename: str) -> str | None:
    """The media type for an image filename, or None for anything else."""
    return MEDIA_TYPES.get(Path(filename).suffix.lower())


def image_from_bytes(name: str, data: bytes) -> Image:
    """Wrap raw bytes as an image; ``name`` decides the media type."""
    media_type = media_type_for(name)
    if media_type is None:
        raise KaltsitError(f"{name} is not a png, jpeg, webp or gif image")
    if len(data) > MAX_IMAGE_BYTES:
        raise KaltsitError(f"{name} is larger than {MAX_IMAGE_BYTES // (1024 * 1024)} MB")
    if not data:
        raise KaltsitError(f"{name} is empty")
    return Image(name=Path(name).name, media_type=media_type, data=data)


def load_image(path: Path) -> Image:
    """Read an image file from disk."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise KaltsitError(f"no image at {path}")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise KaltsitError(f"cannot read {path}: {exc}") from exc
    return image_from_bytes(path.name, data)


def image_part(image: Image) -> dict[str, Any]:
    """One OpenAI-style image content part (a data URL)."""
    encoded = base64.b64encode(image.data).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{image.media_type};base64,{encoded}"},
    }


def content_with_images(text: str, images: Sequence[Image]) -> list[dict[str, Any]]:
    """The user message content for a turn with images: the text, then the images."""
    prompt = text if text.strip() else DEFAULT_PROMPT
    parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    parts.extend(image_part(image) for image in images)
    return parts


def placeholder(text: str, images: Sequence[Image]) -> str:
    """What gets stored in history and memory for a turn that had images."""
    marks = " ".join(f"[image: {image.name}]" for image in images)
    return f"{text}\n{marks}".strip() if text else marks
