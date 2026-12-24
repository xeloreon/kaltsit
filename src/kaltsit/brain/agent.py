"""Agent = brain + bounded memory + tools + response validation.

Every front end (console, Discord, the local call) talks to this, never to a
provider directly. ``build_agent`` wires one from config.
"""

from __future__ import annotations

import logging
import threading

from kaltsit.brain.base import Brain, Message
from kaltsit.brain.compact import compact
from kaltsit.brain.files import FileReader
from kaltsit.brain.knowledge import FactStore
from kaltsit.brain.memory import ConversationMemory
from kaltsit.brain.prompts import SOURCE_PROMPTS, PromptSet
from kaltsit.brain.providers import build_brain
from kaltsit.brain.shell import ShellRunner
from kaltsit.brain.store import TurnStore
from kaltsit.brain.toolbox import Toolbox
from kaltsit.brain.topics import TopicStore
from kaltsit.config import Config
from kaltsit.utils.errors import ProviderError

log = logging.getLogger(__name__)


class KaltsitAgent:
    def __init__(
        self,
        brain: Brain,
        memory: ConversationMemory | None = None,
        store: TurnStore | None = None,
        topics: TopicStore | None = None,
        facts: FactStore | None = None,
        summary_at_chars: int = 0,
        toolbox: Toolbox | None = None,
        max_tool_calls: int = 3,
        prompts: PromptSet | None = None,
    ) -> None:
        self.brain = brain
        # `or` would be wrong here: ConversationMemory defines __len__, so an
        # empty (but configured) memory is falsy.
        self.memory = memory if memory is not None else ConversationMemory()
        self.prompts = prompts if prompts is not None else PromptSet()
        self.system_prompt = f"{self.prompts.get('persona')}\n\n{self.prompts.get('memory_note')}"
        self.store = store
        self.topics = topics
        self.facts = facts
        #: Fold the file into a summary once it passes this many characters; 0 = never.
        self.summary_at_chars = summary_at_chars
        self.toolbox = toolbox
        self.max_tool_calls = max_tool_calls
        # One Kal'tsit, several front ends (terminal, Discord text, Discord voice):
        # turns take this lock so memory and the turn file never interleave.
        self._turn = threading.Lock()

    @property
    def tools_on(self) -> bool:
        """Whether the model gets tools (and so does its own recall).

        Always on when the engine can call tools; otherwise the agent falls back to
        code-side keyword recall and offers none.
        """
        return self.toolbox is not None and self.brain.supports_tools

    def respond(self, user_text: str, *, source: str = "chat") -> str:
        """Generate a reply, recording the turn only if it succeeded.

        ``source`` picks the style prompt: ``voice`` for spoken turns, ``chat``
        for anything read on a screen. Safe to call from several threads; turns
        run one at a time.
        """
        with self._turn:
            return self._respond(user_text, source)

    def _respond(self, user_text: str, source: str) -> str:
        text = (user_text or "").strip()
        if not text:
            raise ProviderError("cannot respond to empty input")
        if source not in SOURCE_PROMPTS:
            raise ProviderError(f"unknown source {source!r}; known: {sorted(SOURCE_PROMPTS)}")

        messages: list[Message] = [{"role": "system", "content": self._system_for(text, source)}]
        messages.extend(self.memory.messages())
        messages.append({"role": "user", "content": text})

        # Log the user turn first: a failed generation is still part of the dialogue.
        self._record("user", text)
        reply = self._run(messages)
        reply = (reply or "").strip()
        if not reply:
            raise ProviderError(f"{self.brain.name} returned an empty response")

        self._record("assistant", reply)
        self.memory.add(text, reply)
        self._maybe_compact()
        return reply

    def _run(self, messages: list[Message]) -> str:
        """One model call, or a capped tool loop when tools are enabled."""
        if not self.tools_on:
            return self.brain.generate(messages)

        assert self.toolbox is not None
        tools = self.toolbox.schemas()
        used = 0
        history = list(messages)
        while True:
            result = self.brain.complete(history, tools=tools)
            if not result.tool_calls:
                return result.text
            if used >= self.max_tool_calls:
                # Out of budget: take the tools away and make it answer with what it has.
                log.warning("tool budget exhausted (%d calls); forcing an answer", used)
                history.append({"role": "system", "content": "Tool budget exhausted — answer now."})
                final = self.brain.complete(history, tools=None)
                if final.tool_calls:
                    raise ProviderError("model kept calling tools after the budget ran out")
                return final.text

            history.append(
                {
                    "role": "assistant",
                    "content": result.text,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {"name": call.name, "arguments": call.arguments},
                        }
                        for call in result.tool_calls
                    ],
                }
            )
            for call in result.tool_calls:
                output = self.toolbox.call(call.name, call.arguments, source="model")
                history.append({"role": "tool", "tool_call_id": call.id, "content": output})
                used += 1

    def _system_for(self, text: str, source: str = "chat") -> str:
        """Persona, plus a code-side recall only when the model has no tools.

        With tools on, the model searches for itself — injecting keyword hits on top
        of that only dilutes the prompt and makes "why did it miss?" unanswerable.
        """
        parts = [self.system_prompt, self.prompts.get(SOURCE_PROMPTS[source])]
        summary = self._summary()
        if summary:
            parts.append(f"Earlier in this conversation:\n{summary}")
        inject_reads = not self.tools_on
        fact_hits = self.facts.search(text) if inject_reads and self.facts is not None else []
        topic_hits = (
            self.topics.search(text, limit=1) if inject_reads and self.topics is not None else []
        )

        if fact_hits:
            lines = "\n".join(f"- {hit['subject']}: {hit['content']}" for hit in fact_hits)
            parts.append(f"Known facts:\n{lines}")
        if topic_hits:
            parts.append(f"Earlier topic — {topic_hits[0]['title']}: {topic_hits[0]['summary']}")

        if self.toolbox is not None and self.tools_on:
            parts.append(self.prompts.get("tool_rules"))
            if self.toolbox.web is not None:
                parts.append(self.prompts.get("web_rules"))
            if self.toolbox.call_control is not None:
                parts.append(self.prompts.get("call_rules"))
            if self.toolbox.files is not None:
                parts.append(self.prompts.get("files_rules"))
            if self.toolbox.shell is not None:
                parts.append(self.prompts.get("shell_rules"))

        # The query is the raw user turn, so this line answers "why did it miss?".
        log.info(
            "recall source=code injected=%s query=%r facts=%d topics=%d",
            inject_reads,
            text[:80],
            len(fact_hits),
            len(topic_hits),
        )
        if fact_hits or topic_hits:
            log.debug(
                "recall hits: facts=%s topics=%s",
                [(hit["subject"], hit["content"]) for hit in fact_hits],
                [(hit["title"], hit["summary"]) for hit in topic_hits],
            )
        return "\n\n".join(parts)

    def _summary(self) -> str | None:
        return self.store.summary() if self.store is not None else None

    def _maybe_compact(self) -> None:
        """Fold the active file into a summary when it grows past the threshold."""
        if not self.summary_at_chars or self.store is None:
            return
        try:
            size = self.store.path.stat().st_size
        except OSError:
            return
        if size < self.summary_at_chars:
            return
        # compact() logs and skips on a failed summary call; it never raises.
        compact(
            self.brain,
            self.store,
            keep_turns=max(2, self.memory.max_turns),
            prompt=self.prompts.get("summary"),
        )

    def _record(self, role: str, text: str) -> None:
        if self.store is not None:
            self.store.append(role, text)


def build_agent(config: Config, engine: str | None = None) -> KaltsitAgent:
    """One Kal'tsit from config: brain, prompts, memory, stores and tools."""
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
    store = TurnStore(config.memory_path)
    # Reload the recent tail so a restart continues the same conversation.
    for user, reply in store.tail(max_turns=config.memory.keep_turns):
        memory.add(user, reply)

    brain = build_brain(config, engine)
    if not brain.supports_tools:
        log.warning(
            "brain %s cannot call tools: no memory/web/call tools, code-side recall", brain.name
        )
    web = None
    if config.web.enabled:
        from kaltsit.api.keenable import KeenableClient

        web = KeenableClient(config.web.api_key)
        log.info("web search: enabled (%s)", "keyed" if config.web.api_key else "keyless")

    shell = None
    if config.command.approval != "off":
        shell = ShellRunner(config.command.approval, config.command.timeout)
        log.info("shell commands: %s", config.command.approval)

    roots = config.files.root_paths()
    files = FileReader(roots) if roots else None
    if files is not None:
        log.info("file tools: %s", ", ".join(str(r) for r in files.roots))

    topics, facts = TopicStore(config.memory_db), FactStore(config.memory_db)
    return KaltsitAgent(
        brain,
        memory,
        store=store,
        topics=topics,
        facts=facts,
        summary_at_chars=config.memory.summary_at_chars,
        toolbox=Toolbox(topics, facts, web, shell=shell, files=files),
        max_tool_calls=config.brain.tool_calls,
        prompts=prompts,
    )
