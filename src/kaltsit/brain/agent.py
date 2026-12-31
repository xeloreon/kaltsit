"""Agent = brain + bounded memory + tools + response validation.

Every front end (console, Discord, the local call) talks to this, never to a
provider directly. ``build_agent`` wires one from config.
"""

from __future__ import annotations

import fcntl
import logging
import shlex
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from kaltsit.brain.base import Brain, Message
from kaltsit.brain.compact import compact
from kaltsit.brain.documents import Document, placeholder_mark, with_documents
from kaltsit.brain.files import FileReader
from kaltsit.brain.images import Image, content_with_images, placeholder
from kaltsit.brain.interrupts import TurnControl, TurnInterrupted
from kaltsit.brain.knowledge import FactStore
from kaltsit.brain.memory import ConversationMemory
from kaltsit.brain.prompts import PromptSet
from kaltsit.brain.providers import build_brain
from kaltsit.brain.shell import ShellRunner
from kaltsit.brain.skills import SkillLibrary
from kaltsit.brain.store import TurnStore
from kaltsit.brain.toolbox import Toolbox
from kaltsit.brain.topics import TopicStore
from kaltsit.config import Config
from kaltsit.gateways import self_command
from kaltsit.utils.errors import ProviderError

log = logging.getLogger(__name__)

#: Which reply-style prompt a turn gets, by where it came from.
STYLE_PROMPTS: dict[str, str] = {"voice": "VOICE_RESPONSE", "chat": "CHAT_RESPONSE"}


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
        self.system_prompt = self.prompts.get("PERSONA")
        if self.prompts.get("MEMORY"):
            heading = self.prompts.get("MEMORY_HEADING")
            self.system_prompt += f"\n\n{heading}\n{self.prompts.get('MEMORY')}"
        self.store = store
        self.topics = topics
        self.facts = facts
        #: Fold the file into a summary once it passes this many characters; 0 = never.
        self.summary_at_chars = summary_at_chars
        self.toolbox = toolbox
        self.max_tool_calls = max_tool_calls
        # One Kal'tsit, several front ends (terminal, Discord text, Discord voice):
        # turns take this lock so memory and the turn file never interleave.
        # Front ends in other processes (the console beside a background gateway)
        # are kept out by the file lock in respond().
        self._turn = threading.Lock()

    @property
    def tools_on(self) -> bool:
        """Whether the model gets tools (and so does its own recall).

        Always on when the engine can call tools; otherwise the agent falls back to
        code-side keyword recall and offers none.
        """
        return self.toolbox is not None and self.brain.supports_tools

    def respond(
        self,
        user_text: str,
        *,
        source: str = "chat",
        control: TurnControl | None = None,
        deliver: Callable[[str], None] | None = None,
        images: Sequence[Image] | None = None,
        documents: Sequence[Document] | None = None,
    ) -> str:
        """Generate a reply, recording the turn only if it succeeded.

        ``source`` picks the style prompt: ``voice`` for spoken turns, ``chat``
        for anything read on a screen. Safe to call from several threads and
        several processes; turns run one at a time.

        With ``control`` (interrupt mode) the turn stops at the next step once a
        follow-up cancels it, raising ``TurnInterrupted`` and recording nothing.
        ``deliver`` runs before the turn is recorded (a call speaks the reply
        there), so a reply cut off mid-sentence is never saved either.
        """
        control = control or TurnControl()
        with self._turn, self._file_lock():
            control.check()
            self._reload_history()
            return self._respond(user_text, source, control, deliver, images, documents)

    @contextmanager
    def _file_lock(self) -> Iterator[None]:
        """Hold ``turn.lock`` beside the turn file for the whole turn.

        The OS drops the lock when the holder exits, crashed or not, so it never
        sticks.
        """
        if self.store is None:
            yield
            return
        self.store.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.store.path.parent / "turn.lock", "w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def _reload_history(self) -> None:
        """Pick up turns another process wrote since our last one."""
        if self.store is None:
            return
        fresh = ConversationMemory(max_turns=self.memory.max_turns)
        for user, reply in self.store.tail(max_turns=self.memory.max_turns):
            fresh.add(user, reply)
        self.memory = fresh

    def _respond(
        self,
        user_text: str,
        source: str,
        control: TurnControl,
        deliver: Callable[[str], None] | None,
        images: Sequence[Image] | None = None,
        documents: Sequence[Document] | None = None,
    ) -> str:
        attached = list(images or [])
        docs = list(documents or [])
        text = (user_text or "").strip()
        if not text and not attached and not docs:
            raise ProviderError("cannot respond to empty input")
        if source not in STYLE_PROMPTS:
            raise ProviderError(f"unknown source {source!r}; known: {sorted(STYLE_PROMPTS)}")
        if attached and not getattr(self.brain, "supports_images", False):
            raise ProviderError(f"{self.brain.name} cannot take images")
        stored = placeholder(text, attached) if attached else text
        for document in docs:
            stored = f"{stored}\n{placeholder_mark(document)}".strip()
        model_text = with_documents(text, docs) if docs else text
        content: Any = content_with_images(model_text, attached) if attached else model_text

        messages: list[Message] = [
            {"role": "system", "content": self._system_for(text or stored, source)}
        ]
        messages.extend(self.memory.messages())
        messages.append({"role": "system", "content": self.prompts.get("HISTORY_NOTE")})
        messages.append({"role": "user", "content": content})

        try:
            reply = (self._run(messages, control) or "").strip()
            if not reply:
                raise ProviderError(f"{self.brain.name} returned an empty response")
            control.check()
            if deliver is not None:
                deliver(reply)
            control.commit()
        except TurnInterrupted:
            raise
        except Exception:
            # A failed generation is still part of the dialogue; an interrupted one is not.
            self._record("user", stored)
            raise

        self._record("user", stored)
        self._record("assistant", reply)
        self.memory.add(stored, reply)
        self._maybe_compact()
        return reply

    def _run(self, messages: list[Message], control: TurnControl) -> str:
        """One model call, or a capped tool loop when tools are enabled."""
        if not self.tools_on:
            return self.brain.generate(messages)

        assert self.toolbox is not None
        tools = self.toolbox.schemas()
        used = 0
        history = list(messages)
        while True:
            control.check()
            result = self.brain.complete(history, tools=tools)
            control.check()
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
                control.check()
                output = self.toolbox.call(call.name, call.arguments, source="model")
                history.append({"role": "tool", "tool_call_id": call.id, "content": output})
                used += 1

    def _system_for(self, text: str, source: str = "chat") -> str:
        """Persona, plus a code-side recall only when the model has no tools.

        With tools on, the model searches for itself — injecting keyword hits on top
        of that only dilutes the prompt and makes "why did it miss?" unanswerable.
        """
        parts = [self.system_prompt, self.prompts.get(STYLE_PROMPTS[source])]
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
            parts.append(self.prompts.get("TOOL_RULES"))
            if self.toolbox.skills is not None and self.toolbox.skills.index():
                lines = [f"- {s.name}: {s.description}" for s in self.toolbox.skills.index()]
                parts.append("\n".join([self.prompts.get("SKILLS_HEADING"), *lines]))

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
            prompt=self.prompts.get("SUMMARY"),
        )

    def _record(self, role: str, text: str) -> None:
        if self.store is not None:
            self.store.append(role, text)


def build_agent(config: Config, engine: str | None = None) -> KaltsitAgent:
    """One Kal'tsit from config: brain, prompts, memory, stores and tools."""
    prompts = PromptSet(config.config_dir)
    for name, source in prompts.sources.items():
        log.info("prompt %s: %s", name, source)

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
    from kaltsit.api.keenable import KeenableClient

    web = KeenableClient(config.web.api_key)
    log.info("web search: %s", "keyed" if config.web.api_key else "keyless")
    shell = ShellRunner(config.command.approval, config.command.timeout)
    log.info("shell commands: %s", config.command.approval)
    files = FileReader(config.files.root_paths())
    log.info("file tools: %s", ", ".join(str(r) for r in files.roots))
    # Skills tell her how to run herself; that differs between the .deb and a checkout.
    skills = SkillLibrary(
        values={"kaltsit": shlex.join(self_command())},
        user_folder=config.config_dir / "skills",
    )
    log.info("skills: %s", ", ".join(s.name for s in skills.index()))

    from kaltsit.brain.clock import Clock
    from kaltsit.scheduler import Scheduler

    clock = Clock(config.timezone)
    schedules = Scheduler()

    topics, facts = TopicStore(config.memory_db), FactStore(config.memory_db)
    return KaltsitAgent(
        brain,
        memory,
        store=store,
        topics=topics,
        facts=facts,
        summary_at_chars=config.memory.summary_at_chars,
        toolbox=Toolbox(
            topics,
            facts,
            web,
            shell=shell,
            files=files,
            skills=skills,
            clock=clock,
            schedules=schedules,
        ),
        max_tool_calls=config.brain.tool_calls,
        prompts=prompts,
    )
