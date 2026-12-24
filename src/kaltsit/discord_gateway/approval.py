"""Approving ``run_command`` from Discord: she asks, the approver types yes.

Text turns ask in the channel the request came from, when the approver can see it;
everything else (voice turns, ``/call``, DMs from someone else) asks the approver in
a DM. Only ``COMMAND_APPROVER_ID`` can answer, and no answer within the timeout is
a no. py-cord is never imported here, so the routing tests without a connection.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from kaltsit.brain.shell import Approver

log = logging.getLogger(__name__)

APPROVAL_SECONDS = 60.0
YES = ("yes", "y")


class ApprovalDesk:
    def __init__(self, client: Any, approver_id: int, timeout: float = APPROVAL_SECONDS) -> None:
        self.client = client
        self.approver_id = approver_id
        self.timeout = timeout
        #: The bot's event loop; set once it is running.
        self.loop: asyncio.AbstractEventLoop | None = None
        self._pending: dict[int, asyncio.Future[str]] = {}

    def approver(self, channel: Any = None) -> Approver:
        """A blocking approver for worker threads; ``channel=None`` means a DM."""

        def approve(command: str) -> bool:
            if not self.approver_id:
                log.warning("command approval: COMMAND_APPROVER_ID is not set; refusing")
                return False
            if self.loop is None or self.loop.is_closed():
                log.warning("command approval: Discord is not running; refusing")
                return False
            future = asyncio.run_coroutine_threadsafe(self.ask(channel, command), self.loop)
            try:
                return future.result(timeout=self.timeout + 30)
            except Exception:
                log.exception("command approval: asking on Discord failed; refusing")
                return False

        return approve

    async def ask(self, channel: Any, command: str) -> bool:
        if channel is None:
            user = self.client.get_user(self.approver_id) or await self.client.fetch_user(
                self.approver_id
            )
            channel = user.dm_channel or await user.create_dm()
        if channel.id in self._pending:
            return False  # one open question per channel keeps answers unambiguous
        answer: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self._pending[channel.id] = answer
        shown = command.replace("```", "`\u200b``")
        try:
            await channel.send(
                f"<@{self.approver_id}> Kal'tsit wants to run:\n```\n{shown}\n```\n"
                f"Reply **yes** to run it; anything else cancels ({self.timeout:g} s)."
            )
            try:
                text = await asyncio.wait_for(answer, self.timeout)
            except TimeoutError:
                await channel.send("No answer, so I did not run it.")
                return False
        finally:
            self._pending.pop(channel.id, None)
        return text.strip().lower().rstrip(".!") in YES

    def offer(self, author_id: int, channel_id: int, content: str) -> bool:
        """Hand a message to an open question; True means it was the answer."""
        if author_id != self.approver_id:
            return False
        answer = self._pending.get(channel_id)
        if answer is None or answer.done():
            return False
        answer.set_result(content)
        return True

    def channel_for(self, channel: Any, *, is_dm: bool, author_id: int) -> Any:
        """Where a text turn's question goes: its own channel if the approver sees it."""
        return channel if not is_dm or author_id == self.approver_id else None
