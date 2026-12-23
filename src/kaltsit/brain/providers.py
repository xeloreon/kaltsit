"""Every LLM provider in one module.

Each class is a thin adapter: shape the messages, call the transport in
``kaltsit.api``, return the text. They live together because each is only a few
lines; the complexity (HTTP, SDKs, parsing) is in ``api/``.

Adding an engine: write one class here + a transport in ``api/``, then add the
row to ``ENGINES``. Engines read the same ``BrainConfig`` fields (``api_key``,
``model``, ``base_url``, ``max_tokens``, ``timeout``), so config never grows a
per-vendor key.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

from kaltsit.api.claude import ClaudeClient
from kaltsit.api.gemma import GemmaClient
from kaltsit.api.opencode import OpenCodeClient
from kaltsit.api.openrouter import OpenRouterClient
from kaltsit.api.types import Completion
from kaltsit.brain.agent import KaltsitAgent
from kaltsit.brain.base import Brain, Message, split_system
from kaltsit.brain.knowledge import FactStore
from kaltsit.brain.memory import ConversationMemory
from kaltsit.brain.prompts import FALLBACK_SYSTEM, PromptSet
from kaltsit.brain.store import TurnStore
from kaltsit.brain.toolbox import Toolbox
from kaltsit.brain.topics import TopicStore
from kaltsit.config import BRAIN_ENGINES, BrainConfig, Config
from kaltsit.utils.errors import ConfigError

log = logging.getLogger(__name__)

_FALLBACK_SYSTEM = FALLBACK_SYSTEM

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


class GemmaBrain:
    name = "gemma"

    def __init__(self, config: BrainConfig) -> None:
        self._client = GemmaClient(
            config.base_url or DEFAULT_BASE_URLS["gemma"],
            api_key=config.api_key,
            model=config.model or DEFAULT_MODELS["gemma"],
            timeout=config.timeout,
            reasoning=config.reasoning,
        )

    def generate(self, messages: Sequence[Message]) -> str:
        return self.complete(messages).text

    def complete(
        self, messages: Sequence[Message], *, tools: Sequence[dict[str, Any]] | None = None
    ) -> Completion:
        return self._client.complete(messages, tools=tools)


class ClaudeBrain:
    name = "claude"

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
            system=system or _FALLBACK_SYSTEM,
            model=self._model,
            max_tokens=self._max_tokens,
        ).text

    def complete(
        self, messages: Sequence[Message], *, tools: Sequence[dict[str, Any]] | None = None
    ) -> Completion:
        # The anthropic SDK path has no tool wiring yet: answer without tools.
        return Completion(text=self.generate(messages))


class OpenCodeBrain:
    """OpenCode Zen / Go: OpenAI-compatible, one key for both tiers."""

    name = "opencode"

    def __init__(self, config: BrainConfig) -> None:
        self._client = OpenCodeClient(
            config.base_url or DEFAULT_BASE_URLS["opencode"],
            api_key=config.require_api_key("opencode"),
            model=config.model or DEFAULT_MODELS["opencode"],
            timeout=config.timeout,
            reasoning=config.reasoning,
        )

    def generate(self, messages: Sequence[Message]) -> str:
        return self.complete(messages).text

    def complete(
        self, messages: Sequence[Message], *, tools: Sequence[dict[str, Any]] | None = None
    ) -> Completion:
        return self._client.complete(messages, tools=tools)


class OpenRouterBrain:
    name = "openrouter"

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


def build_agent(config: Config, engine: str | None = None) -> KaltsitAgent:
    prompts = PromptSet(config.brain.config_dir)
    from_disk = sorted(name for name, src in prompts.sources.items() if src != "built-in")
    log.info(
        "prompts: %d from %s, %d built-in %s",
        len(from_disk),
        config.brain.config_dir,
        len(prompts.texts) - len(from_disk),
        from_disk or "",
    )

    memory = ConversationMemory(
        max_turns=config.memory.keep_turns,
    )
    store = TurnStore(config.data_dir / "memory.jsonl")
    # Reload the recent tail so a restart continues the same conversation.
    for user, reply in store.tail(max_turns=config.memory.keep_turns):
        memory.add(user, reply)
    web = None
    if config.web.enabled:
        from kaltsit.api.keenable import KeenableClient

        web = KeenableClient(config.web.api_key)
        log.info("web search: enabled (%s)", "keyed" if config.web.api_key else "keyless")
        if config.brain.tools == "off":
            log.warning("WEB_SEARCH=true but BRAIN_TOOLS=off — web tools will not be offered")

    memory_db = config.data_dir / "memory.db"
    topics, facts = TopicStore(memory_db), FactStore(memory_db)
    return KaltsitAgent(
        build_brain(config, engine),
        memory,
        store=store,
        topics=topics,
        facts=facts,
        summary_at_chars=config.memory.summary_at_chars,
        toolbox=Toolbox(topics, facts, web),
        tool_mode=config.brain.tools,
        max_tool_calls=config.brain.tool_calls,
        prompts=prompts,
    )
