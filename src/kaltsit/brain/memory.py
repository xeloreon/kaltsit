"""Bounded conversation memory.

History is kept as real turns and sent as ``user``/``assistant`` messages, so the
model sees dialogue instead of prose pasted into the system prompt. Only the turn
count is enforced: ``max_turns`` bounds the prompt, ``MEMORY_SUMMARY_AT_CHARS``
bounds the file on disk.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kaltsit.brain.base import Message


@dataclass
class ConversationMemory:
    max_turns: int = 8
    _turns: list[tuple[str, str]] = field(default_factory=list)

    def add(self, user: str, assistant: str) -> None:
        self._turns.append((user, assistant))
        self._enforce()

    def messages(self) -> list[Message]:
        """Flatten history into OpenAI-style messages, oldest first."""
        out: list[Message] = []
        for user, assistant in self._turns:
            out.append({"role": "user", "content": user})
            out.append({"role": "assistant", "content": assistant})
        return out

    def _enforce(self) -> None:
        while len(self._turns) > max(1, self.max_turns):
            self._turns.pop(0)

    def __len__(self) -> int:
        return len(self._turns)
