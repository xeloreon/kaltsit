"""Agent = brain + bounded memory + response validation.

The pipeline talks to this, never to a provider directly.
"""

from __future__ import annotations

import logging
import threading

from kaltsit.brain.base import Brain, Message
from kaltsit.brain.compact import compact
from kaltsit.brain.knowledge import FactStore
from kaltsit.brain.memory import ConversationMemory
from kaltsit.brain.persona import build_system_prompt
from kaltsit.brain.prompts import SOURCE_PROMPTS, PromptSet
from kaltsit.brain.store import TurnSink
from kaltsit.brain.toolbox import Toolbox
from kaltsit.brain.topics import TopicStore
from kaltsit.utils.errors import ProviderError

log = logging.getLogger(__name__)


class KaltsitAgent:
    def __init__(
        self,
        brain: Brain,
        memory: ConversationMemory | None = None,
        system_prompt: str | None = None,
        store: TurnSink | None = None,
        topics: TopicStore | None = None,
        facts: FactStore | None = None,
        summary_at_chars: int = 0,
        toolbox: Toolbox | None = None,
        tool_mode: str = "off",
        max_tool_calls: int = 3,
        prompts: PromptSet | None = None,
    ) -> None:
        self.brain = brain
        # `or` would be wrong here: ConversationMemory defines __len__, so an
        # empty (but configured) memory is falsy.
        self.memory = memory if memory is not None else ConversationMemory()
        self.prompts = prompts if prompts is not None else PromptSet()
        self.system_prompt = system_prompt or build_system_prompt(
            persona=self.prompts.get("persona"),
            memory_instruction=self.prompts.get("memory_note"),
        )
        self.store = store
        self.topics = topics
        self.facts = facts
        #: Fold the file into a summary once it passes this many characters; 0 = never.
        self.summary_at_chars = summary_at_chars
        self.toolbox = toolbox
        self.tool_mode = tool_mode
        self.max_tool_calls = max_tool_calls
        # One Kal'tsit, several front ends (terminal, Discord text, Discord voice):
        # turns take this lock so memory and the turn file never interleave.
        self._turn = threading.Lock()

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
        if self.toolbox is None or self.tool_mode == "off":
            return self.brain.generate(messages)

        tools = self.toolbox.schemas(self.tool_mode)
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
        inject_reads = self.toolbox is None or self.tool_mode == "off"
        fact_hits = self.facts.search(text) if inject_reads and self.facts is not None else []
        topic_hits = (
            self.topics.search(text, limit=1) if inject_reads and self.topics is not None else []
        )

        if fact_hits:
            lines = "\n".join(f"- {hit['subject']}: {hit['content']}" for hit in fact_hits)
            parts.append(f"Known facts:\n{lines}")
        if topic_hits:
            parts.append(f"Earlier topic — {topic_hits[0]['title']}: {topic_hits[0]['summary']}")

        if self.toolbox is not None and self.tool_mode != "off":
            hint = f"\n{self.prompts.get('tool_force')}" if self.tool_mode == "always" else ""
            parts.append(self.prompts.get("tool_rules") + hint)
            if self.toolbox.web is not None:
                parts.append(self.prompts.get("web_rules"))
            if self.toolbox.call_control is not None:
                parts.append(self.prompts.get("call_rules"))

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
        getter = getattr(self.store, "summary", None)
        value = getter() if callable(getter) else None
        return str(value) if value else None

    def _maybe_compact(self) -> None:
        """Fold the active file into a summary when it grows past the threshold."""
        if not self.summary_at_chars or self.store is None:
            return
        path = getattr(self.store, "path", None)
        try:
            size = path.stat().st_size if path is not None else 0
        except OSError:
            return
        if size < self.summary_at_chars:
            return
        try:
            compact(
                self.brain,
                self.store,  # type: ignore[arg-type]
                keep_turns=max(2, self.memory.max_turns),
                prompt=self.prompts.get("summary"),
            )
        except ProviderError as exc:
            log.warning("compaction skipped: %s", exc)

    def _record(self, role: str, text: str) -> None:
        if self.store is not None:
            self.store.append(role, text)

    def reset(self) -> None:
        self.memory.reset()

    @property
    def use_memory(self) -> bool:
        return len(self.memory) > 0
