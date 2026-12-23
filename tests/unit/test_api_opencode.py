"""OpenCode transport: URL shape, auth, one real POST against a local server."""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from kaltsit.api.chat_completions.client import USER_AGENT
from kaltsit.api.opencode import OpenCodeClient
from kaltsit.utils.errors import ConfigError, ProviderError


class TestUrl(unittest.TestCase):
    def test_zen_base_with_v1_is_not_doubled(self):
        client = OpenCodeClient("https://opencode.ai/zen/v1")
        self.assertEqual(client.url, "https://opencode.ai/zen/v1/chat/completions")

    def test_go_base_with_v1(self):
        client = OpenCodeClient("https://opencode.ai/zen/go/v1/")
        self.assertEqual(client.url, "https://opencode.ai/zen/go/v1/chat/completions")

    def test_bare_host_gets_v1(self):
        client = OpenCodeClient("https://example.test")
        self.assertEqual(client.url, "https://example.test/v1/chat/completions")

    def test_missing_base_url_rejected(self):
        with self.assertRaises(ConfigError):
            OpenCodeClient("")

    def test_headers_and_payload(self):
        client = OpenCodeClient("https://x", api_key="k", model="deepseek-v4-flash")
        headers = client.build_headers()
        self.assertEqual(headers["Authorization"], "Bearer k")
        self.assertEqual(headers["User-Agent"], USER_AGENT)
        # Go rejects requests without this header (HTTP 400 MissingSessionID).
        self.assertEqual(headers["x-opencode-session"], client.session_id)
        self.assertEqual(len(client.session_id), 32)
        self.assertEqual(
            client.build_payload([{"role": "user", "content": "hi"}]),
            {"messages": [{"role": "user", "content": "hi"}], "model": "deepseek-v4-flash"},
        )

    def test_reasoning_effort_is_sent_only_when_set(self):
        messages = [{"role": "user", "content": "hi"}]
        self.assertNotIn("reasoning_effort", OpenCodeClient("https://x").build_payload(messages))
        payload = OpenCodeClient("https://x", reasoning="none").build_payload(messages)
        self.assertEqual(payload["reasoning_effort"], "none")

    def test_parse_errors_name_opencode(self):
        client = OpenCodeClient("https://x")
        with self.assertRaises(ProviderError) as ctx:
            client.parse_response({"choices": []})
        self.assertIn("opencode", str(ctx.exception))
        with self.assertRaises(ProviderError):
            client.parse_response({"choices": [{"message": {"content": "  "}}]})


class TestRoundTrip(unittest.TestCase):
    def test_complete_posts_and_parses(self):
        seen: dict = {}
        reply = json.dumps({"model": "m", "choices": [{"message": {"content": " hi "}}]}).encode()

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers["Content-Length"])
                seen["path"] = self.path
                seen["auth"] = self.headers.get("Authorization")
                seen["body"] = json.loads(self.rfile.read(length))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, format, *args):  # noqa: A002 - base signature
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        client = OpenCodeClient(
            f"http://127.0.0.1:{server.server_port}/v1", api_key="sk-test", model="m"
        )
        completion = client.complete([{"role": "user", "content": "hello"}])

        self.assertEqual(completion.text, "hi")
        self.assertEqual(seen["path"], "/v1/chat/completions")
        self.assertEqual(seen["auth"], "Bearer sk-test")
        self.assertEqual(
            seen["body"],
            {"messages": [{"role": "user", "content": "hello"}], "model": "m"},
        )

    def test_usage_and_tool_calls_are_logged(self):
        reply = json.dumps(
            {
                "model": "m",
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "search_facts",
                                        "arguments": '{"query": "kafka"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 8,
                    "total_tokens": 128,
                    "completion_tokens_details": {"reasoning_tokens": 5},
                    "prompt_tokens_details": {"cached_tokens": 64},
                    "cost": 0,
                    "opencode": {"billing_source": "go", "list_cost": 1.2e-05},
                },
            }
        ).encode()

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, format, *args):  # noqa: A002 - base signature
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        client = OpenCodeClient(
            f"http://127.0.0.1:{server.server_port}/v1", api_key="sk-test", model="m"
        )
        with self.assertLogs("kaltsit.api.chat_completions.client", level="DEBUG") as logs:
            completion = client.complete([{"role": "user", "content": "hello"}])

        self.assertEqual(completion.tool_calls[0].name, "search_facts")
        output = "\n".join(logs.output)
        self.assertIn("usage: prompt=120 completion=8 total=128 reasoning=5 cached=64", output)
        self.assertIn("cost: 0 billing=go list=1.2e-05", output)
        self.assertIn("tool_calls: [('search_facts', '{\"query\": \"kafka\"}')]", output)


if __name__ == "__main__":
    unittest.main()
