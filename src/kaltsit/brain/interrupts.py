"""Interrupt mode: a follow-up replaces the reply still being worked on.

A front end calls :meth:`Interrupts.begin` with each new input from one person
(the key). If that person's previous turn has not been delivered yet, it is
cancelled and the two inputs are joined, so one new reply answers both. The
agent checks the turn's :class:`TurnControl` between steps and raises
:class:`TurnInterrupted` instead of recording anything; a turn is recorded only
through :meth:`TurnControl.commit`, after which it can no longer be cancelled.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field

from kaltsit.brain.documents import Document
from kaltsit.brain.images import Image

log = logging.getLogger(__name__)


class TurnInterrupted(Exception):
    """The turn was replaced by a follow-up; nothing of it is recorded."""


class TurnControl:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.cancelled = False
        self.committed = False

    def cancel(self) -> bool:
        """Cancel unless already committed; True when the turn is (now) cancelled."""
        with self._lock:
            if self.committed:
                return False
            self.cancelled = True
            return True

    def check(self) -> None:
        if self.cancelled:
            raise TurnInterrupted

    def commit(self) -> None:
        """The point of no return: after this a follow-up starts a new turn."""
        with self._lock:
            if self.cancelled:
                raise TurnInterrupted
            self.committed = True


@dataclass
class Turn:
    text: str
    control: TurnControl = field(default_factory=TurnControl)
    images: list[Image] = field(default_factory=list)
    documents: list[Document] = field(default_factory=list)


class Interrupts:
    """The turn in progress per person, for one front end (``name`` labels the logs)."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._active: dict[Hashable, Turn] = {}
        self._lock = threading.Lock()

    def begin(
        self,
        key: Hashable,
        text: str,
        images: Sequence[Image] | None = None,
        documents: Sequence[Document] | None = None,
    ) -> Turn | None:
        """Start a turn for ``text`` (with its images/documents), folding in the unfinished turn.

        Empty ``text`` with no attachments (a cough that cut her off, then
        transcribed to nothing) only restarts a turn that was already cancelled;
        None when there is nothing to answer.
        """
        text = text.strip()
        attached = list(images or [])
        docs = list(documents or [])
        with self._lock:
            old = self._active.get(key)
            if old is not None and (text or attached or docs or old.control.cancelled):
                running = not old.control.cancelled
                if old.control.cancel():
                    if running:
                        log.info(
                            "%s: follow-up from %s; dropping the reply in progress", self.name, key
                        )
                    log.info(
                        "%s: answering %s's dropped turn and follow-up together", self.name, key
                    )
                    text = f"{old.text}\n{text}" if text else old.text
                    attached = [*old.images, *attached]
                    docs = [*old.documents, *docs]
            if not text and not attached and not docs:
                return None
            turn = Turn(text, images=attached, documents=docs)
            self._active[key] = turn
            return turn

    def interrupt(self, key: Hashable) -> Turn | None:
        """Cancel the person's turn now (they started talking).

        Returns the turn only when this call cancelled it, so a caller polling while
        someone talks acts once.
        """
        with self._lock:
            old = self._active.get(key)
            if old is None or old.control.cancelled or not old.control.cancel():
                return None
            log.info("%s: %s cut in; dropping the reply in progress", self.name, key)
            return old

    def end(self, key: Hashable, turn: Turn) -> None:
        """Forget a finished turn; a cancelled one stays to be folded into the next."""
        with self._lock:
            if self._active.get(key) is turn and not turn.control.cancelled:
                del self._active[key]
