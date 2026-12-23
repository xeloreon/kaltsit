"""One ``/v1/chat/completions`` POST for any OpenAI-compatible endpoint.

Gemma and OpenCode both speak this shape. Subclasses set ``label`` and an optional
``hint`` so errors name the right thing, and may add headers.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any

from kaltsit import __version__
from kaltsit.api.types import Completion, Message, ToolCall
from kaltsit.utils.errors import ConfigError, ProviderError

log = logging.getLogger(__name__)

#: Gateways sit behind Cloudflare, which 403s (error code 1010) on a generic
#: urllib User-Agent, so every request identifies this client.
USER_AGENT = f"kaltsit-ai-agent/{__version__}"


class ChatCompletionsClient:
    label = "provider"
    hint = ""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str = "",
        model: str = "",
        timeout: float = 60.0,
        reasoning: str = "default",
    ) -> None:
        if not base_url:
            raise ConfigError(f"{self.label} requires a base_url (BRAIN_BASE_URL)")
        base = base_url.rstrip("/")
        # Accept both "https://host" and "https://host/v1" as the configured base.
        path = "/chat/completions" if base.endswith("/v1") else "/v1/chat/completions"
        self.url = f"{base}{path}"
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.reasoning = reasoning

    def build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def build_payload(
        self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"messages": list(messages)}
        if self.model:
            payload["model"] = self.model
        if tools:
            payload["tools"] = list(tools)
        if self.reasoning and self.reasoning != "default":
            payload["reasoning_effort"] = self.reasoning
        return payload

    def parse_response(self, data: dict[str, Any]) -> Completion:
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(f"{self.label} returned no choices: {str(data)[:300]}")
        choice = choices[0]
        message = choice.get("message") or {}
        text = (message.get("content") or "").strip()
        calls = [
            ToolCall(
                id=str(call.get("id") or ""),
                name=str((call.get("function") or {}).get("name") or ""),
                arguments=str((call.get("function") or {}).get("arguments") or "{}"),
            )
            for call in message.get("tool_calls") or []
        ]
        if not text and not calls:
            raise ProviderError(f"{self.label} returned an empty message")
        usage = data.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        log.debug(
            "%s usage: prompt=%s completion=%s total=%s reasoning=%s cached=%s",
            self.label,
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
            usage.get("total_tokens"),
            details.get("reasoning_tokens"),
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        )
        billing = usage.get("opencode") or {}
        if billing or usage.get("cost") is not None:
            log.debug(
                "%s cost: %s billing=%s list=%s allowance=%s",
                self.label,
                usage.get("cost"),
                billing.get("billing_source"),
                billing.get("list_cost"),
                billing.get("allowance"),
            )
        if calls:
            log.debug(
                "%s tool_calls: %s",
                self.label,
                [(call.name, call.arguments) for call in calls],
            )
        return Completion(
            text=text,
            model=data.get("model"),
            finish_reason=choice.get("finish_reason"),
            tool_calls=calls,
        )

    def complete(
        self, messages: Sequence[Message], *, tools: Sequence[dict[str, Any]] | None = None
    ) -> Completion:
        """POST one request and normalize the response."""
        body = json.dumps(self.build_payload(messages, tools)).encode("utf-8")
        request = urllib.request.Request(
            self.url, data=body, headers=self.build_headers(), method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise ProviderError(f"{self.label} API error {exc.code}: {detail}") from exc
        except Exception as exc:
            suffix = f" ({self.hint})" if self.hint else ""
            message = f"{self.label} request to {self.url} failed: {exc}{suffix}"
            raise ProviderError(message) from exc
        return self.parse_response(data)
