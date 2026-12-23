"""Chat-side logic shared by remote transports (Discord today).

Deliberately free of any network library so the filtering and splitting rules can
be tested without a token, a connection or an event loop.
"""

from __future__ import annotations

import logging
from typing import Protocol

from kaltsit.config import DiscordConfig

log = logging.getLogger(__name__)

#: Discord rejects anything longer; splitting is the transport's limit, not ours.
MAX_MESSAGE = 2000


class Responder(Protocol):
    """What the bridge needs from the agent: one text turn."""

    def respond(self, user_text: str, *, source: str = "chat") -> str: ...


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

    def reply(self, text: str) -> list[str]:
        """One brain turn, split for the transport."""
        return split_message(self.agent.respond(text, source="chat"))
