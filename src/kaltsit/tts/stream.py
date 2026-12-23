"""Text streaming for TTS: sentence splitting plus a cancellable pipeline.

Pure Python, no audio or SDK imports, so it unit-tests instantly.
"""

from __future__ import annotations

import queue
import re
import threading
from collections.abc import Callable, Generator, Iterable
from typing import Any

# Sentence terminators plus hard newlines; ellipsis and full-width variants
# included because LLMs emit them.
SENTENCE_BOUNDARY = re.compile(r"(?<=[.。．！？!?…])\s*|\n+")

_SENTINEL = object()


def split_sentences(text: str) -> list[str]:
    """Split text into synthesis-sized sentences, dropping empties."""
    if not text:
        return []
    parts = SENTENCE_BOUNDARY.split(text)
    return [part.strip() for part in parts if part and part.strip()]


def pipeline(
    generator_fn: Callable[[], Iterable[Any]],
    queue_size: int = 1,
) -> Generator[Any, None, None]:
    """Run a generator in a daemon thread, relaying items through a bounded queue.

    Cancellable: the consumer sets a flag in its ``finally`` block, so a producer
    blocked on a full queue exits instead of leaking a thread when the consumer
    raises or is interrupted.
    """
    items: queue.Queue[Any] = queue.Queue(maxsize=max(1, queue_size))
    cancelled = threading.Event()

    def put(item: Any) -> bool:
        while not cancelled.is_set():
            try:
                items.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def produce() -> None:
        try:
            for item in generator_fn():
                if not put(item):
                    return
        except Exception as exc:  # relayed to the consumer below
            put(exc)
        finally:
            put(_SENTINEL)

    thread = threading.Thread(target=produce, name="tts-producer", daemon=True)
    thread.start()
    try:
        while True:
            item = items.get()
            if item is _SENTINEL:
                return
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        cancelled.set()
        thread.join(timeout=5.0)


def stream_audio(
    sentences: Iterable[str],
    synthesize: Callable[[str], Any],
    *,
    pipelined: bool = True,
) -> Generator[Any, None, None]:
    """Synthesize each sentence, optionally overlapping with the consumer."""
    sentence_list = list(sentences)
    if not sentence_list:
        return
    if not pipelined:
        for sentence in sentence_list:
            yield synthesize(sentence)
        return
    yield from pipeline(lambda: (synthesize(s) for s in sentence_list))
