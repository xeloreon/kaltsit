"""A single Claude Messages API call, with no knowledge of prompts or memory."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from kaltsit.api.types import Completion, Message
from kaltsit.utils.errors import ConfigError, ProviderError


class ClaudeClient:
    """Thin wrapper over ``anthropic.Anthropic().messages.create``.

    ``client`` is injectable so tests can pass a fake SDK object; in production
    it is constructed lazily, which keeps this module importable without the
    ``anthropic`` package installed.
    """

    def __init__(
        self,
        api_key: str,
        *,
        timeout: float = 60.0,
        max_retries: int = 2,
        client: Any = None,
    ) -> None:
        if not api_key:
            raise ConfigError("ClaudeClient requires an api_key (BRAIN_API_KEY)")
        if client is None:
            from anthropic import Anthropic  # pyright: ignore[reportMissingImports]

            client = Anthropic(api_key=api_key, timeout=timeout, max_retries=max_retries)
        self._client = client

    def complete(
        self,
        messages: Sequence[Message],
        *,
        system: str,
        model: str,
        max_tokens: int,
    ) -> Completion:
        """POST one message request and normalize the response."""
        try:
            response = self._client.messages.create(
                system=system,
                messages=list(messages),
                model=model,
                max_tokens=max_tokens,
            )
        except Exception as exc:
            raise ProviderError(f"claude request failed: {exc}") from exc

        texts = [
            block.text
            for block in (getattr(response, "content", None) or [])
            if getattr(block, "type", "") == "text"
        ]
        if not texts:
            raise ProviderError(
                "claude returned no text block "
                f"(stop_reason={getattr(response, 'stop_reason', 'unknown')})"
            )
        return Completion(
            text="".join(texts).strip(),
            model=getattr(response, "model", None),
            finish_reason=getattr(response, "stop_reason", None),
        )
