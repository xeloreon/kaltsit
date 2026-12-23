"""OpenRouter transport: argument forwarding and response normalization."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from kaltsit.api.openrouter import OpenRouterClient
from kaltsit.utils.errors import ConfigError, ProviderError


class FakeChat:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.kwargs = None

    def send(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.response


def choice(content, finish_reason="stop"):
    return SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)


class TestOpenRouterClient(unittest.TestCase):
    def test_forwards_model_and_messages(self):
        chat = FakeChat(response=SimpleNamespace(choices=[choice("hi")], model="x/y"))
        client = OpenRouterClient("key", client=SimpleNamespace(chat=chat))
        messages = [{"role": "user", "content": "hello"}]

        client.complete(messages, model="x/y")

        self.assertEqual(chat.kwargs["model"], "x/y")
        self.assertEqual(chat.kwargs["messages"], messages)

    def test_reasoning_is_sent_only_when_set(self):
        chat = FakeChat(response=SimpleNamespace(choices=[choice("hi")]))
        client = OpenRouterClient("key", client=SimpleNamespace(chat=chat))
        client.complete([], model="m")
        self.assertNotIn("reasoning", chat.kwargs)
        client.complete([], model="m", reasoning="low")
        self.assertEqual(chat.kwargs["reasoning"], {"effort": "low"})

    def test_normalizes_response(self):
        chat = FakeChat(response=SimpleNamespace(choices=[choice("  hi  ")], model="x/y"))
        client = OpenRouterClient("key", client=SimpleNamespace(chat=chat))
        completion = client.complete([], model="x/y")
        self.assertEqual(completion.text, "hi")
        self.assertEqual(completion.model, "x/y")
        self.assertEqual(completion.finish_reason, "stop")

    def test_no_choices_raises(self):
        client = OpenRouterClient(
            "key",
            client=SimpleNamespace(chat=FakeChat(response=SimpleNamespace(choices=[]))),
        )
        with self.assertRaises(ProviderError):
            client.complete([], model="m")

    def test_empty_message_raises(self):
        chat = FakeChat(response=SimpleNamespace(choices=[choice(None)]))
        client = OpenRouterClient("key", client=SimpleNamespace(chat=chat))
        with self.assertRaises(ProviderError):
            client.complete([], model="m")

    def test_sdk_error_is_wrapped(self):
        chat = FakeChat(error=RuntimeError("rate limited"))
        client = OpenRouterClient("key", client=SimpleNamespace(chat=chat))
        with self.assertRaises(ProviderError) as ctx:
            client.complete([], model="m")
        self.assertIn("rate limited", str(ctx.exception))

    def test_empty_key_rejected(self):
        with self.assertRaises(ConfigError):
            OpenRouterClient("", client=object())


if __name__ == "__main__":
    unittest.main()
