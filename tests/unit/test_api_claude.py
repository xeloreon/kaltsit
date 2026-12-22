"""Claude transport: argument forwarding and response normalization."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from kaltsit.api.claude import ClaudeClient
from kaltsit.utils.errors import ConfigError, ProviderError


class FakeMessagesAPI:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.response


def make_client(**kwargs):
    sdk = SimpleNamespace(messages=FakeMessagesAPI(**kwargs))
    return ClaudeClient("test-key", client=sdk), sdk.messages


def text_block(text):
    return SimpleNamespace(type="text", text=text)


class TestClaudeClient(unittest.TestCase):
    def test_forwards_request_parameters(self):
        response = SimpleNamespace(
            content=[text_block("hello")],
            model="claude-test",
            stop_reason="end_turn",
        )
        client, messages_api = make_client(response=response)
        conversation = [{"role": "user", "content": "hi"}]

        client.complete(conversation, system="be cold", model="claude-test", max_tokens=42)

        self.assertEqual(messages_api.kwargs["system"], "be cold")
        self.assertEqual(messages_api.kwargs["model"], "claude-test")
        self.assertEqual(messages_api.kwargs["max_tokens"], 42)
        self.assertEqual(messages_api.kwargs["messages"], conversation)

    def test_normalizes_response(self):
        response = SimpleNamespace(
            content=[text_block("  as you wish.  ")],
            model="claude-test",
            stop_reason="end_turn",
        )
        client, _ = make_client(response=response)
        completion = client.complete([], system="s", model="m", max_tokens=1)

        self.assertEqual(completion.text, "as you wish.")
        self.assertEqual(completion.model, "claude-test")
        self.assertEqual(completion.finish_reason, "end_turn")

    def test_joins_multiple_text_blocks(self):
        response = SimpleNamespace(
            content=[text_block("one "), text_block("two")],
            model="m",
            stop_reason="end_turn",
        )
        client, _ = make_client(response=response)
        self.assertEqual(client.complete([], system="s", model="m", max_tokens=1).text, "one two")

    def test_ignores_non_text_blocks(self):
        response = SimpleNamespace(
            content=[SimpleNamespace(type="tool_use", text=None), text_block("ok")],
            model="m",
            stop_reason="end_turn",
        )
        client, _ = make_client(response=response)
        self.assertEqual(client.complete([], system="s", model="m", max_tokens=1).text, "ok")

    def test_no_text_block_raises(self):
        response = SimpleNamespace(content=[], model="m", stop_reason="max_tokens")
        client, _ = make_client(response=response)
        with self.assertRaises(ProviderError) as ctx:
            client.complete([], system="s", model="m", max_tokens=1)
        self.assertIn("max_tokens", str(ctx.exception))

    def test_sdk_error_is_wrapped(self):
        client, _ = make_client(error=RuntimeError("401 unauthorized"))
        with self.assertRaises(ProviderError) as ctx:
            client.complete([], system="s", model="m", max_tokens=1)
        self.assertIn("401", str(ctx.exception))

    def test_empty_key_rejected(self):
        with self.assertRaises(ConfigError):
            ClaudeClient("", client=object())


if __name__ == "__main__":
    unittest.main()
