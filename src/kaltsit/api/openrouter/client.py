"""A single OpenRouter chat completion, with no knowledge of prompts or memory."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from kaltsit.api.types import Completion, Message
from kaltsit.utils.errors import ConfigError, ProviderError


class OpenRouterClient:
    def __init__(self, api_key: str, *, client: Any = None) -> None:
        if not api_key:
            raise ConfigError("OpenRouterClient requires an api_key (BRAIN_API_KEY)")
        if client is None:
            from openrouter import OpenRouter  # pyright: ignore[reportMissingImports]

            client = OpenRouter(api_key=api_key)
        self._client = client

    def complete(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        reasoning: str = "default",
    ) -> Completion:
        extra: dict[str, Any] = {}
        if reasoning and reasoning != "default":
            extra["reasoning"] = {"effort": reasoning}
        try:
            response = self._client.chat.send(model=model, messages=list(messages), **extra)
        except Exception as exc:
            raise ProviderError(f"openrouter request failed: {exc}") from exc

        choices = getattr(response, "choices", None) or []
        if not choices:
            raise ProviderError("openrouter returned no choices")

        choice = choices[0]
        message = getattr(choice, "message", None)
        text = (getattr(message, "content", None) or "").strip()
        if not text:
            raise ProviderError("openrouter returned an empty message")
        return Completion(
            text=text,
            model=getattr(response, "model", None),
            finish_reason=getattr(choice, "finish_reason", None),
        )
