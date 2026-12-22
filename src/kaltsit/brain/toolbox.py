"""The memory tool surface the model can call.

Reads and writes are separate tools so the model picks one deliberately: four
readers over topics and facts, two writers that add-or-update. Everything is
keyword/FTS underneath — the model picks better terms than the raw user sentence.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from kaltsit.brain.knowledge import FactStore
from kaltsit.brain.prompts import TOOL_FORCE, TOOL_RULES
from kaltsit.brain.topics import TopicStore

log = logging.getLogger(__name__)

#: Prompt text lives in ``prompts.py``; these aliases keep the imports stable.
INSTRUCTIONS = TOOL_RULES
ALWAYS_HINT = TOOL_FORCE


def _function(name: str, description: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties},
        },
    }


SCHEMAS: list[dict[str, Any]] = [
    _function(
        "search_facts",
        "Search known facts about the user, their projects and tools by keyword. "
        "Short keywords, not sentences.",
        {"query": {"type": "string", "description": "keywords"}},
    ),
    _function(
        "read_fact",
        "Read the current value of one fact by its subject key, plus earlier values if it changed.",
        {"subject": {"type": "string", "description": "e.g. llm_model"}},
    ),
    _function(
        "search_topics",
        "Search summaries of earlier conversation topics by keyword.",
        {"query": {"type": "string", "description": "keywords"}},
    ),
    _function(
        "read_topic",
        "Read the full summary of one earlier conversation topic by its id.",
        {"id": {"type": "integer", "description": "topic id"}},
    ),
    _function(
        "save_fact",
        "Store or update one durable fact about the user, their projects or tools. "
        "The subject key identifies it: a new value replaces the old one, which stays "
        "in history.",
        {
            "subject": {"type": "string", "description": "short stable key, e.g. llm_model"},
            "content": {"type": "string", "description": "one sentence"},
        },
    ),
    _function(
        "save_topic",
        "Record or update a conversation topic with a short title and summary. "
        "Pass an id to rewrite an existing topic.",
        {
            "title": {"type": "string", "description": "a few words"},
            "summary": {"type": "string", "description": "under 60 words"},
            "id": {"type": "integer", "description": "existing topic id; omit to create"},
        },
    ),
]


WEB_SCHEMAS: list[dict[str, Any]] = [
    _function(
        "web_search",
        "Search the live web. Use short keywords, not sentences. Returns titles, "
        "URLs and snippets.",
        {"query": {"type": "string", "description": "keywords"}},
    ),
    _function(
        "web_fetch",
        "Read one web page as markdown. Give a url from web_search, or any page the user mentions.",
        {
            "url": {"type": "string", "description": "page url"},
            "prompt": {
                "type": "string",
                "description": "optional: the question to answer from the page",
            },
        },
    ),
]

CALL_SCHEMAS: list[dict[str, Any]] = [
    _function("join_voice", "Join the Discord voice channel the user is in.", {}),
    _function("leave_voice", "Leave the Discord voice channel.", {}),
]

#: A fetched page is simple to ask for twice; the cap keeps the context sane.
FETCH_CHARS = 6000


class Toolbox:
    """Executes tool calls against the two stores, plus the web and the voice call
    when those are attached.

    ``call`` is the voice-call controller (``join() -> str``, ``leave() -> str``); only
    the Discord bot attaches one, so other front ends never see the tools.
    """

    def __init__(
        self, topics: TopicStore, facts: FactStore, web: Any = None, call: Any = None
    ) -> None:
        self.topics = topics
        self.facts = facts
        self.web = web
        self.call_control = call

    def schemas(self, mode: str) -> list[dict[str, Any]] | None:
        if mode == "off":
            return None
        schemas = list(SCHEMAS)
        if self.web is not None:
            schemas += WEB_SCHEMAS
        if self.call_control is not None:
            schemas += CALL_SCHEMAS
        return schemas

    def call(self, name: str, arguments: str, *, source: str = "model") -> str:
        """Run one tool; always returns text, never raises at the model.

        ``source`` records who asked: ``model`` when it came out of a tool_calls
        response, ``code`` when a code path (compaction) drove it.
        """
        try:
            args = json.loads(arguments or "{}")
        except ValueError:
            return f"error: arguments were not JSON: {arguments[:100]!r}"
        if not isinstance(args, dict):
            return "error: arguments must be an object"

        handler = self._handlers().get(name)
        if handler is None:
            return f"error: unknown tool {name!r}"
        try:
            result = handler(args)
        except Exception as exc:  # a tool must never take the turn down
            log.warning("tool %s source=%s failed: %s", name, source, exc)
            return f"error: {exc}"
        log.info(
            "tool %s source=%s args=%s -> %d chars",
            name,
            source,
            (arguments or "{}")[:120],
            len(result),
        )
        return result

    def _handlers(self) -> dict[str, Any]:
        handlers = self._memory_handlers()
        if self.web is not None:
            handlers["web_search"] = self._web_search
            handlers["web_fetch"] = self._web_fetch
        if self.call_control is not None:
            handlers["join_voice"] = lambda _args: self.call_control.join()
            handlers["leave_voice"] = lambda _args: self.call_control.leave()
        return handlers

    def _memory_handlers(self) -> dict[str, Any]:
        return {
            "search_facts": self._search_facts,
            "read_fact": self._read_fact,
            "search_topics": self._search_topics,
            "read_topic": self._read_topic,
            "save_fact": self._save_fact,
            "save_topic": self._save_topic,
        }

    def _web_search(self, args: dict[str, Any]) -> str:
        query = str(args.get("query") or "").strip()
        if not query:
            return "error: web_search needs a query"
        hits = self.web.search(query)
        if not hits:
            return f"no results for {query!r}"
        return "\n".join(f"- {hit['title']}\n  {hit['url']}\n  {hit['snippet']}" for hit in hits)

    def _web_fetch(self, args: dict[str, Any]) -> str:
        url = str(args.get("url") or "").strip()
        if not url:
            return "error: web_fetch needs a url"
        prompt = str(args.get("prompt") or "").strip() or None
        text = self.web.fetch(url, prompt=prompt)
        if len(text) > FETCH_CHARS:
            text = text[:FETCH_CHARS] + "\n…[truncated]"
        return text

    def _search_facts(self, args: dict[str, Any]) -> str:
        hits = self.facts.search(str(args.get("query") or ""), limit=3)
        if not hits:
            return "no facts matched"
        return "\n".join(f"- {hit['subject']}: {hit['content']}" for hit in hits)

    def _read_fact(self, args: dict[str, Any]) -> str:
        subject = str(args.get("subject") or "").strip()
        current = self.facts.get(subject)
        if current is None:
            return f"no fact stored under {subject!r}"
        lines = [f"{current['subject']}: {current['content']}"]
        earlier = self.facts.history(subject)[1:4]
        if earlier:
            lines.append("earlier: " + "; ".join(str(fact["content"]) for fact in earlier))
        return "\n".join(lines)

    def _search_topics(self, args: dict[str, Any]) -> str:
        hits = self.topics.search(str(args.get("query") or ""), limit=2)
        if not hits:
            return "no topics matched"
        return "\n".join(f"- topic {hit['id']}: {hit['title']} — {hit['summary']}" for hit in hits)

    def _read_topic(self, args: dict[str, Any]) -> str:
        try:
            topic = self.topics.get(int(args.get("id")))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return "error: id must be an integer"
        if topic is None:
            return f"no topic with id {args.get('id')}"
        return f"{topic['title']}\n{topic['summary']}"

    def _save_fact(self, args: dict[str, Any]) -> str:
        subject = str(args.get("subject") or "").strip()
        content = str(args.get("content") or "").strip()
        if not subject or not content:
            return "error: save_fact needs a subject and content"
        self.facts.remember(subject, content)
        return f"stored: {subject} = {content}"

    def _save_topic(self, args: dict[str, Any]) -> str:
        title = str(args.get("title") or "").strip()
        summary = str(args.get("summary") or "").strip()
        if not title or not summary:
            return "error: save_topic needs a title and summary"
        if args.get("id") is not None:
            try:
                topic_id = int(args["id"])
            except (TypeError, ValueError):
                return "error: id must be an integer"
            updated = self.topics.update(topic_id, title, summary)
            return f"updated topic {topic_id}" if updated else f"no topic with id {topic_id}"
        return f"created topic {self.topics.add(title, summary)}"
