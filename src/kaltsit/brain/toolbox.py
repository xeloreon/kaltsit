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
from kaltsit.brain.topics import TopicStore

log = logging.getLogger(__name__)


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

FILE_SCHEMAS: list[dict[str, Any]] = [
    _function(
        "list_files",
        "List a folder: subfolders end with /, files show their size. "
        "Relative paths start at the user's home folder.",
        {"path": {"type": "string", "description": "folder; empty means home"}},
    ),
    _function(
        "read_file",
        "Read a text file with line numbers. Long files are cut; pass start_line to continue.",
        {
            "path": {"type": "string", "description": "file path"},
            "start_line": {"type": "integer", "description": "first line to read, default 1"},
        },
    ),
    _function(
        "search_files",
        "Find files whose name or text contains the query (case-insensitive). "
        "Returns path:line: text.",
        {
            "query": {"type": "string", "description": "text to look for"},
            "path": {"type": "string", "description": "folder to search; empty means home"},
        },
    ),
]

SHELL_SCHEMAS: list[dict[str, Any]] = [
    _function(
        "run_command",
        "Run one bash command on the user's machine (cwd: their home folder). "
        "Returns the exit status and output. May need the user's approval.",
        {"command": {"type": "string", "description": "the bash command"}},
    ),
]

SKILL_SCHEMAS: list[dict[str, Any]] = [
    _function(
        "read_skill",
        "Load one of your skills (a guide listed in your instructions) by name. "
        "Pass file to open another file the skill points to.",
        {
            "name": {"type": "string", "description": "the skill's name"},
            "file": {"type": "string", "description": "optional: a file inside the skill"},
        },
    ),
]

TIME_SCHEMAS: list[dict[str, Any]] = [
    _function(
        "current_time",
        "The current date and time. Pass an IANA timezone (e.g. Asia/Jakarta, UTC) when "
        "the user asks about another place; omit it for the default timezone.",
        {"timezone": {"type": "string", "description": "IANA timezone name, optional"}},
    ),
]

SCHEDULE_SCHEMAS: list[dict[str, Any]] = [
    _function(
        "schedule",
        "Schedule a one-time prompt (a reminder) to run at a later time. Confirm the date, "
        "time and wording with the user first. The prompt runs once, and the reply goes to "
        "the chat where it was scheduled.",
        {
            "when": {
                "type": "string",
                "description": "ISO 8601 date-time with UTC offset, e.g. 2026-12-31T18:00:00+07:00",
            },
            "what": {"type": "string", "description": "the prompt to run at that time"},
        },
    ),
    _function(
        "list_schedules",
        "List the pending scheduled prompts (id, time, where, prompt).",
        {},
    ),
    _function(
        "cancel_schedule",
        "Cancel one pending scheduled prompt by its id.",
        {"id": {"type": "string", "description": "schedule id from schedule or list_schedules"}},
    ),
]

CALL_SCHEMAS: list[dict[str, Any]] = [
    _function("join_voice", "Join the Discord voice channel the user is in.", {}),
    _function("leave_voice", "Leave the Discord voice channel.", {}),
    _function(
        "deafen_self",
        "Deafen or undeafen yourself in the Discord voice call. While deafened you hear "
        "nothing said in the call.",
        {"on": {"type": "boolean", "description": "true to deafen, false to undeafen"}},
    ),
    _function(
        "mute_self",
        "Mute or unmute yourself in the Discord voice call. While muted you stay silent "
        "in the call but still hear it.",
        {"on": {"type": "boolean", "description": "true to mute, false to unmute"}},
    ),
    _function(
        "voice_status",
        "Check your Discord voice status: the servers you are in, whether you are in a "
        "voice channel, its connection state, your own mute/deafen state and every "
        "member in your channel with theirs.",
        {},
    ),
]

#: A fetched page is simple to ask for twice; the cap keeps the context sane.
FETCH_CHARS = 6000


def _on_flag(args: dict[str, Any]) -> bool:
    """The ``on`` argument of an on/off tool: anything but a false word means true."""
    return str(args.get("on", True)).lower() not in ("false", "0", "no")


def _topic_id(args: dict[str, Any]) -> int | None:
    try:
        return int(args["id"])
    except (KeyError, TypeError, ValueError):
        return None


class Toolbox:
    """Executes tool calls against the two stores, the web, files, the shell and the
    voice call. ``build_agent`` always attaches web, files and shell; a tool group
    whose backend is not attached is simply not offered.

    ``call_control`` is the voice-call controller (``join()``, ``leave()``,
    ``deafen(on)``, ``mute(on)``, ``status()``, each returning text); only the Discord
    bot attaches one, so other front ends never see those tools. ``clock`` (``Clock``) is
    attached by ``build_agent`` and always on.
    """

    def __init__(
        self,
        topics: TopicStore,
        facts: FactStore,
        web: Any = None,
        call_control: Any = None,
        shell: Any = None,
        files: Any = None,
        skills: Any = None,
        clock: Any = None,
        schedules: Any = None,
    ) -> None:
        self.topics = topics
        self.facts = facts
        self.web = web
        self.call_control = call_control
        self.shell = shell
        self.files = files
        self.skills = skills
        self.clock = clock
        self.schedules = schedules

    def schemas(self) -> list[dict[str, Any]]:
        schemas = list(SCHEMAS)
        if self.web is not None:
            schemas += WEB_SCHEMAS
        if self.call_control is not None:
            schemas += CALL_SCHEMAS
        if self.files is not None:
            schemas += FILE_SCHEMAS
        if self.shell is not None:
            schemas += SHELL_SCHEMAS
        if self.skills is not None:
            schemas += SKILL_SCHEMAS
        if self.clock is not None:
            schemas += TIME_SCHEMAS
        if self.schedules is not None:
            schemas += SCHEDULE_SCHEMAS
        return schemas

    def call(self, name: str, arguments: str, *, source: str = "model") -> str:
        """Run one tool; always returns text, never raises at the model.

        ``source`` records who asked: ``model`` when it came out of a tool_calls
        response, ``code`` if a code path ever drives a tool directly.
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
            handlers["deafen_self"] = lambda args: self.call_control.deafen(_on_flag(args))
            handlers["mute_self"] = lambda args: self.call_control.mute(_on_flag(args))
            handlers["voice_status"] = lambda _args: self.call_control.status()
        if self.files is not None:
            handlers["list_files"] = lambda args: self.files.list(str(args.get("path") or ""))
            handlers["read_file"] = self._read_file
            handlers["search_files"] = lambda args: self.files.search(
                str(args.get("query") or ""), str(args.get("path") or "")
            )
        if self.shell is not None:
            handlers["run_command"] = lambda args: self.shell.run(str(args.get("command") or ""))
        if self.skills is not None:
            handlers["read_skill"] = lambda args: self.skills.read(
                str(args.get("name") or ""), str(args.get("file") or "SKILL.md")
            )
        if self.clock is not None:
            handlers["current_time"] = lambda args: self.clock.at(str(args.get("timezone") or ""))
        if self.schedules is not None:
            handlers["schedule"] = lambda args: self.schedules.schedule(
                str(args.get("when") or ""), str(args.get("what") or "")
            )
            handlers["list_schedules"] = lambda _args: self.schedules.list()
            handlers["cancel_schedule"] = lambda args: self.schedules.cancel(
                str(args.get("id") or "")
            )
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

    def _read_file(self, args: dict[str, Any]) -> str:
        try:
            start = int(args.get("start_line") or 1)
        except (TypeError, ValueError):
            return "error: start_line must be an integer"
        return self.files.read(str(args.get("path") or ""), start)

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
        topic_id = _topic_id(args)
        if topic_id is None:
            return "error: id must be an integer"
        topic = self.topics.get(topic_id)
        if topic is None:
            return f"no topic with id {topic_id}"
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
            topic_id = _topic_id(args)
            if topic_id is None:
                return "error: id must be an integer"
            updated = self.topics.update(topic_id, title, summary)
            return f"updated topic {topic_id}" if updated else f"no topic with id {topic_id}"
        return f"created topic {self.topics.add(title, summary)}"
