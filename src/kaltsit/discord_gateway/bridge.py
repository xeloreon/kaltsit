"""Discord chat rules: who to answer, and splitting replies at 2000 chars.

Free of py-cord so the rules test without a token, a connection or an event loop.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from kaltsit.brain.documents import Document
from kaltsit.brain.images import Image
from kaltsit.brain.interrupts import TurnControl
from kaltsit.config import DiscordConfig
from kaltsit.scheduler import Target, use_target

#: Discord rejects anything longer; splitting is the transport's limit, not ours.
MAX_MESSAGE = 2000


class Responder(Protocol):
    """What the bridge needs from the agent: one text turn."""

    def respond(
        self,
        user_text: str,
        *,
        source: str = "chat",
        control: TurnControl | None = None,
        images: Sequence[Image] | None = None,
        documents: Sequence[Document] | None = None,
    ) -> str: ...


def split_message(text: str, limit: int = MAX_MESSAGE) -> list[str]:
    """Split on paragraph, then line, then word boundaries — never mid-word."""
    remaining = (text or "").strip()
    chunks: list[str] = []
    while len(remaining) > limit:
        cut = remaining.rfind("\n\n", 0, limit)
        if cut <= 0:
            cut = remaining.rfind("\n", 0, limit)
        if cut <= 0:
            cut = remaining.rfind(" ", 0, limit)
        if cut <= 0:
            cut = limit
        chunks.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks


class ChatBridge:
    """Decides whose messages to answer and turns them into reply chunks."""

    def __init__(self, agent: Responder, config: DiscordConfig) -> None:
        self.agent = agent
        self.channel_id = config.channel_id
        self.allowed = config.allowed_ids()

    def accepts(
        self,
        *,
        author_id: int,
        is_bot: bool,
        channel_id: int,
        is_dm: bool,
    ) -> bool:
        """True when this message is for us: right person, right place."""
        if is_bot:
            return False
        if self.allowed and author_id not in self.allowed:
            return False
        if is_dm:
            return True
        # Without a configured channel the bot stays out of guilds entirely.
        return bool(self.channel_id) and channel_id == self.channel_id

    def reply(
        self,
        text: str,
        control: TurnControl,
        images: Sequence[Image] | None = None,
        documents: Sequence[Document] | None = None,
        target: Target | None = None,
    ) -> list[str]:
        """One brain turn, split for the transport; a follow-up may cancel it."""
        extra: dict[str, Any] = {}
        if images:
            extra["images"] = images
        if documents:
            extra["documents"] = documents
        with use_target(target):
            answer = self.agent.respond(text, source="chat", control=control, **extra)
        return split_message(answer)
