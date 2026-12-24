"""Discord command approval: only the approver's typed yes counts, silence is a no."""

from __future__ import annotations

import asyncio
import threading
import unittest

from kaltsit.discord_gateway.approval import ApprovalDesk

ME, SOMEONE = 418, 999


class FakeChannel:
    def __init__(self, channel_id: int) -> None:
        self.id = channel_id
        self.sent: list[str] = []

    async def send(self, text: str) -> None:
        self.sent.append(text)


class FakeUser:
    def __init__(self) -> None:
        self.dm_channel = None
        self.dm = FakeChannel(77)

    async def create_dm(self):
        self.dm_channel = self.dm
        return self.dm


class FakeClient:
    def __init__(self) -> None:
        self.user = FakeUser()

    def get_user(self, user_id):
        return self.user if user_id == ME else None


async def answered(desk: ApprovalDesk, channel, reply: str | None, *, author=ME):
    """Ask, then let a message arrive in ``channel`` the way on_message would."""
    asking = asyncio.ensure_future(desk.ask(channel, "ls ~"))
    await asyncio.sleep(0)
    target = channel or desk.client.user.dm
    if reply is not None:
        handled = desk.offer(author, target.id, reply)
        if author != ME:
            assert not handled
            desk.offer(ME, target.id, "no")
    return await asking


class TestAsk(unittest.TestCase):
    def test_typed_yes_approves(self):
        desk, channel = ApprovalDesk(FakeClient(), ME), FakeChannel(1)
        self.assertTrue(asyncio.run(answered(desk, channel, "Yes!")))
        self.assertIn("ls ~", channel.sent[0])
        self.assertIn(f"<@{ME}>", channel.sent[0])

    def test_anything_else_cancels(self):
        desk = ApprovalDesk(FakeClient(), ME)
        self.assertFalse(asyncio.run(answered(desk, FakeChannel(1), "hmm, what does it do?")))

    def test_someone_else_cannot_approve(self):
        desk = ApprovalDesk(FakeClient(), ME)
        self.assertFalse(asyncio.run(answered(desk, FakeChannel(1), "yes", author=SOMEONE)))

    def test_no_answer_is_a_no(self):
        desk, channel = ApprovalDesk(FakeClient(), ME, timeout=0.05), FakeChannel(1)
        self.assertFalse(asyncio.run(answered(desk, channel, None)))
        self.assertIn("did not run", channel.sent[-1])

    def test_no_channel_asks_in_a_dm(self):
        client = FakeClient()
        desk = ApprovalDesk(client, ME)
        self.assertTrue(asyncio.run(answered(desk, None, "y")))
        self.assertIn("ls ~", client.user.dm.sent[0])


class TestOffer(unittest.TestCase):
    def test_ordinary_messages_pass_through(self):
        desk = ApprovalDesk(FakeClient(), ME)
        self.assertFalse(desk.offer(ME, 1, "yes"))  # nothing pending: a normal chat turn


class TestChannelFor(unittest.TestCase):
    def test_routing(self):
        desk, channel = ApprovalDesk(FakeClient(), ME), object()
        self.assertIs(desk.channel_for(channel, is_dm=False, author_id=SOMEONE), channel)
        self.assertIs(desk.channel_for(channel, is_dm=True, author_id=ME), channel)
        self.assertIsNone(desk.channel_for(channel, is_dm=True, author_id=SOMEONE))


class TestBlockingApprover(unittest.TestCase):
    def test_refuses_without_an_approver_id_or_a_running_bot(self):
        self.assertFalse(ApprovalDesk(FakeClient(), 0).approver()("ls"))
        self.assertFalse(ApprovalDesk(FakeClient(), ME).approver()("ls"))

    def test_a_worker_thread_waits_for_the_answer_on_the_bot_loop(self):
        desk, channel = ApprovalDesk(FakeClient(), ME), FakeChannel(1)
        result: list[bool] = []

        async def bot():
            desk.loop = asyncio.get_running_loop()
            worker = threading.Thread(target=lambda: result.append(desk.approver(channel)("ls")))
            worker.start()
            while not channel.sent:
                await asyncio.sleep(0.01)
            desk.offer(ME, 1, "yes")
            await asyncio.to_thread(worker.join)

        asyncio.run(bot())
        self.assertEqual(result, [True])


if __name__ == "__main__":
    unittest.main()
