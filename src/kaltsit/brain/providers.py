"""Every LLM provider in one module.

Each class is a thin adapter: shape the messages, call the transport in
``kaltsit.api``, return the text. They live together because each is only a few
lines; the complexity (HTTP, SDKs, parsing) is in ``api/``.

Adding an engine: write one class here + a transport in ``api/``, then add the
row to ``ENGINES``. Engines read the same ``BrainConfig`` fields (``api_key``,
``model``, ``base_url``, ``max_tokens``, ``timeout``, ``reasoning``), so config
never grows a per-vendor key.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

from kaltsit.api.chat_completions import ChatCompletionsClient
from kaltsit.api.claude import ClaudeClient
from kaltsit.api.gemma import GemmaClient
from kaltsit.api.opencode import OpenCodeClient
from kaltsit.api.openrouter import OpenRouterClient
from kaltsit.api.types import Completion
from kaltsit.brain.base import Brain, Message, split_system
from kaltsit.config import BRAIN_ENGINES, BrainConfig, Config
from kaltsit.utils.errors import ConfigError

log = logging.getLogger(__name__)

#: Used when ``BRAIN_MODEL`` is empty, so one install can switch engines freely.
DEFAULT_MODELS = {
    "gemma": "",
    "claude": "claude-haiku-4-5-20251001",
    "openrouter": "poolside/laguna-xs-2.1:free",
    "opencode": "deepseek-v4-flash",
}

#: Used when ``BRAIN_BASE_URL`` is empty; only the self-hosted/gateway engines need one.
DEFAULT_BASE_URLS = {
    "gemma": "https://panda-fit-forcibly.ngrok-free.app",
    "opencode": "https://opencode.ai/inference",  # Go: .../inference/go
}


class _ChatCompletionsBrain:
    """Any OpenAI-compatible endpoint: subclasses pick the name and transport."""

    name: str
    client_cls: type[ChatCompletionsClient]
    key_required: bool
    supports_tools = True
    supports_images = True

    def __init__(self, config: BrainConfig) -> None:
        self._client = self.client_cls(
            config.base_url or DEFAULT_BASE_URLS[self.name],
            api_key=config.require_api_key(self.name) if self.key_required else config.api_key,
            model=config.model or DEFAULT_MODELS[self.name],
            timeout=config.timeout,
            reasoning=config.reasoning,
        )

    def generate(self, messages: Sequence[Message]) -> str:
        return self.complete(messages).text

    def complete(
        self, messages: Sequence[Message], *, tools: Sequence[dict[str, Any]] | None = None
    ) -> Completion:
        return self._client.complete(messages, tools=tools)


class GemmaBrain(_ChatCompletionsBrain):
    name, client_cls, key_required = "gemma", GemmaClient, False


class ClaudeBrain:
    name = "claude"
    supports_tools = False  # the anthropic SDK path has no tool wiring yet
    supports_images = False  # its content is plain strings, not multimodal parts

    def __init__(self, config: BrainConfig) -> None:
        self._client = ClaudeClient(
            config.require_api_key("claude"),
            timeout=config.timeout,
            max_retries=2,
        )
        self._model = config.model or DEFAULT_MODELS["claude"]
        self._max_tokens = config.max_tokens
        if config.reasoning != "default":
            log.warning("BRAIN_REASONING=%s is not wired for claude yet; ignored", config.reasoning)

    def generate(self, messages: Sequence[Message]) -> str:
        system, conversation = split_system(messages)
        return self._client.complete(
            conversation,
            system=system,
            model=self._model,
            max_tokens=self._max_tokens,
        ).text

    def complete(
        self, messages: Sequence[Message], *, tools: Sequence[dict[str, Any]] | None = None
    ) -> Completion:
        return Completion(text=self.generate(messages))


class OpenCodeBrain(_ChatCompletionsBrain):
    """OpenCode Zen / Go: OpenAI-compatible, one key for both tiers."""

    name, client_cls, key_required = "opencode", OpenCodeClient, True


class OpenRouterBrain:
    name = "openrouter"
    supports_tools = False  # the SDK call does not pass tools yet
    supports_images = True

    def __init__(self, config: BrainConfig) -> None:
        self._client = OpenRouterClient(config.require_api_key("openrouter"))
        self._model = config.model or DEFAULT_MODELS["openrouter"]
        self._reasoning = config.reasoning

    def generate(self, messages: Sequence[Message]) -> str:
        return self._client.complete(messages, model=self._model, reasoning=self._reasoning).text

    def complete(
        self, messages: Sequence[Message], *, tools: Sequence[dict[str, Any]] | None = None
    ) -> Completion:
        return Completion(text=self.generate(messages))


ENGINES: dict[str, Callable[[BrainConfig], Brain]] = {
    "gemma": GemmaBrain,
    "claude": ClaudeBrain,
    "openrouter": OpenRouterBrain,
    "opencode": OpenCodeBrain,
}

assert tuple(ENGINES) == BRAIN_ENGINES, "engine registry and config disagree"


def build_brain(config: Config, engine: str | None = None) -> Brain:
    """Instantiate the configured brain, failing loudly on unknown names."""
    name = (engine or config.brain.engine or "gemma").strip().lower()
    if name not in ENGINES:
        raise ConfigError(f"unknown brain engine {name!r}; choose from {sorted(ENGINES)}")
    return ENGINES[name](config.brain)
