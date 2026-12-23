"""The one interface every LLM provider implements.

Adding a model means adding a module that satisfies this Protocol, a transport in
``kaltsit.api``, and one entry in ``kaltsit.brain.providers`` — no edits to the
pipeline.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from kaltsit.api.types import Completion, Message


def split_system(messages: Sequence[Message]) -> tuple[str, list[Message]]:
    """Separate the system message(s) from the conversation.

    SDKs disagree about whether ``system`` is a message or a parameter, so the
    canonical list is split here for the SDK-backed engines (Claude today).
    """
    system = "\n\n".join(message["content"] for message in messages if message["role"] == "system")
    conversation: list[Message] = [
        Message(role=message["role"], content=message["content"])
        for message in messages
        if message["role"] != "system"
    ]
    return system, conversation


@runtime_checkable
class Brain(Protocol):
    name: str
    #: Whether ``complete`` honours ``tools``. Without it the agent falls back to
    #: code-side recall and offers no tools.
    supports_tools: bool

    def generate(self, messages: Sequence[Message]) -> str:
        """Return the assistant's reply for a full OpenAI-style message list."""
        ...

    def complete(
        self, messages: Sequence[Message], *, tools: Sequence[dict[str, Any]] | None = None
    ) -> Completion:
        """Same call, but keep ``tool_calls`` for engines that support them."""
        ...
