"""Gemma transport: URL/payload/header construction, response parsing, one real POST.

No network: the round-trip tests hit a throwaway ``http.server`` on localhost.
"""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from kaltsit.api.chat_completions.client import USER_AGENT
from kaltsit.api.gemma import GemmaClient
from kaltsit.utils.errors import ConfigError, ProviderError


class TestGemmaClient(unittest.TestCase):
    def test_url_construction_strips_trailing_slash(self):
        client = GemmaClient("https://example.test/")
        self.assertEqual(client.url, "https://example.test/v1/chat/completions")

    def test_missing_base_url_rejected(self):
        with self.assertRaises(ConfigError):
            GemmaClient("")

    def test_headers_without_key(self):
        self.assertEqual(
            GemmaClient("https://x").build_headers(),
            {"Content-Type": "application/json", "User-Agent": USER_AGENT},
        )

    def test_headers_with_key(self):
        headers = GemmaClient("https://x", api_key="secret").build_headers()
        self.assertEqual(headers["Authorization"], "Bearer secret")

    def test_payload_omits_empty_model(self):
        payload = GemmaClient("https://x").build_payload([{"role": "user", "content": "hi"}])
        self.assertEqual(payload, {"messages": [{"role": "user", "content": "hi"}]})

    def test_payload_includes_model_when_set(self):
        payload = GemmaClient("https://x", model="gemma-4b").build_payload([])
        self.assertEqual(payload["model"], "gemma-4b")

    def test_parse_response(self):
        completion = GemmaClient("https://x").parse_response(
            {
                "model": "gemma-4b",
                "choices": [{"message": {"content": "  hello  "}, "finish_reason": "stop"}],
            }
        )
        self.assertEqual(completion.text, "hello")
        self.assertEqual(completion.model, "gemma-4b")
        self.assertEqual(completion.finish_reason, "stop")

    def test_parse_no_choices_raises(self):
        with self.assertRaises(ProviderError):
            GemmaClient("https://x").parse_response({"choices": []})

    def test_parse_empty_content_raises(self):
        with self.assertRaises(ProviderError):
            GemmaClient("https://x").parse_response({"choices": [{"message": {"content": "   "}}]})

    def test_parse_missing_message_raises(self):
        with self.assertRaises(ProviderError):
            GemmaClient("https://x").parse_response({"choices": [{}]})


class TestGemmaRoundTrip(unittest.TestCase):
    """One real POST against a throwaway local server."""

    def serve(self, status: int, body: bytes):
        seen: dict = {}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers["Content-Length"])
                seen["path"] = self.path
                seen["body"] = json.loads(self.rfile.read(length))
                seen["auth"] = self.headers.get("Authorization")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):  # noqa: A002 - base signature
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}", seen

    def test_complete_posts_payload_and_parses(self):
        url, seen = self.serve(
            200,
            json.dumps(
                {"model": "gemma-4b", "choices": [{"message": {"content": " hi "}}]}
            ).encode(),
        )
        completion = GemmaClient(url, api_key="k", model="gemma-4b").complete(
            [{"role": "user", "content": "hello"}]
        )
        self.assertEqual(completion.text, "hi")
        self.assertEqual(seen["path"], "/v1/chat/completions")
        self.assertEqual(seen["auth"], "Bearer k")
        self.assertEqual(
            seen["body"],
            {"messages": [{"role": "user", "content": "hello"}], "model": "gemma-4b"},
        )

    def test_http_error_becomes_provider_error(self):
        url, _ = self.serve(500, b"boom")
        with self.assertRaises(ProviderError) as ctx:
            GemmaClient(url).complete([{"role": "user", "content": "x"}])
        self.assertIn("500", str(ctx.exception))
        self.assertIn("boom", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
