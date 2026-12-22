"""Compaction: fold the old half of the active file into one paragraph.

The model writes the prose; this module only does the bookkeeping. Nothing is
extracted into topics or facts here — the brain saves those through its tools —
so the only thing lost when turns leave the file is their exact wording, which is
archived rather than deleted.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from kaltsit.brain.base import Brain, Message
from kaltsit.brain.prompts import SUMMARY
from kaltsit.brain.store import TurnStore
from kaltsit.utils.errors import ProviderError

log = logging.getLogger(__name__)

PROMPT = SUMMARY


def summarize(
    brain: Brain,
    turns: Sequence[tuple[str, str]],
    *,
    previous: str | None = None,
    prompt: str = PROMPT,
) -> str | None:
    """One call: merge ``previous`` and ``turns`` into a paragraph.

    Returns None on any provider failure — the caller must then leave the active
    file alone rather than drop turns it could not summarize.
    """
    transcript = "\n".join(f"User: {user}\nAssistant: {reply}" for user, reply in turns)
    body = f"Previous summary:\n{previous}\n\nNew turns:\n{transcript}" if previous else transcript
    messages: list[Message] = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": body},
    ]
    try:
        reply = brain.generate(messages)
    except ProviderError as exc:
        log.warning("summary call failed: %s", exc)
        return None
    text = (reply or "").strip()
    if not text:
        log.warning("summary call returned nothing")
        return None
    return text


def compact(
    brain: Brain,
    store: TurnStore,
    *,
    keep_turns: int = 8,
    prompt: str = PROMPT,
) -> dict[str, object]:
    """Summarize all but the last ``keep_turns`` pairs, archive them, trim the file."""
    turns = store.load()
    if len(turns) <= keep_turns:
        return {"turns": 0, "summary": None}

    old, keep = turns[:-keep_turns], turns[-keep_turns:]
    previous = store.summary()
    summary = summarize(brain, old, previous=previous, prompt=prompt)
    if summary is None:
        return {"turns": 0, "summary": None}

    store.archive(old, summary=previous)
    store.replace(keep, summary=summary)
    log.info("summarized source=code turns=%d chars=%d", len(old), len(summary))
    return {"turns": len(old), "summary": summary}
