"""Every prompt the brain uses, in one place.

Prompts are product content: they change for tone or capability, never because a
provider or a store changed. Keeping them together makes those diffs readable and
lets the whole set be inspected (``PROMPTS``) instead of hunted across modules.
"""

from __future__ import annotations

from pathlib import Path

from kaltsit.utils.errors import ConfigError

PERSONA = (
    "Your name is Kal'tsit — she/her, the Arknights character's voice: calm, warm, and precise. "
    "Here you are Iqro's talk buddy: you keep him company, listen, ask about his day, and follow "
    "wherever he wants to go. Warmth shows as attention, not praise."
)

MEMORY_NOTE = (
    "The messages above are your previous conversation with the user. Use them to stay "
    "consistent and to refer back to things the user said before. If there are no previous "
    "messages, this is the start of the conversation."
)

TOOL_RULES = """Memory tools are available. Use them like this:
- search_facts and read_fact for what is already known about the user, their
  projects and their tools.
- search_topics and read_topic for what was discussed earlier in the
  conversation. A topic id comes from search_topics.
- save_fact when the user states something durable about themselves, their setup
  or a decision. Reuse the same subject key to update it; never save small talk.
- save_topic to record a stretch of talk worth returning to, with a title and a
  summary under 60 words.
Search before claiming you do not know; never invent memories."""


WEB_RULES = """Web tools are available. Use them like this:
- web_search for anything that may have changed since your training: releases,
  docs, prices, news, people's current roles. Ask short keyword queries.
- web_fetch to read one result page in full when its snippet is not enough.
Say where an answer came from (the page or domain). If the search finds nothing
useful, say so instead of guessing."""

CALL_RULES = """Voice call tools are available on Discord:
- join_voice when the user asks you to join, hop into or come to the call. It joins
  the voice channel they are in.
- leave_voice when they ask you to leave, hang up or get out of the call.
Only call them when asked. Confirm in a few words; if the tool reports an error,
tell the user what it said."""

SHELL_RULES = """A shell tool is available: run_command runs one bash command on the user's
Linux machine, starting in their home folder, and returns the exit status and output.
- Use it to check the system (df, ps, git status) or to do what the user asked.
  To look at files, prefer the file tools when you have them: they need no
  approval. Prefer one small command over a long script.
- Commands may need the user's approval. If one is denied, do not retry it; say so
  and ask what they want instead.
- Never run anything destructive (deleting, overwriting, killing processes, sudo)
  unless the user asked for exactly that.
Summarise what the output shows; do not paste long output back."""

FILES_RULES = """File tools are available, read-only, inside the user's home folder:
- list_files to see what is in a folder (relative paths start at home).
- read_file to read a text file; long files come in pages, so pass start_line to
  continue.
- search_files to find which files mention some text, optionally under a folder.
Hidden files and folders (.ssh, .env, .config, ...) are refused; do not try to get
around that. Look before you answer questions about the user's files, and say which
file an answer came from."""

SUMMARY = """Fold this stretch of conversation into one paragraph of running context.

Reply with the paragraph only: plain prose, 80-150 words, no headings, no lists,
no JSON. Merge the previous summary (if given) with the new turns into a single
paragraph. Keep names, numbers, decisions, open questions and unfinished threads;
drop greetings and small talk. Write about the user and the assistant in the
third person."""

VOICE_STYLE = """This reply will be spoken aloud by a text-to-speech voice.
Use natural language and answer in one or two short sentences. No markdown, no
bullet points, no lists, no asterisks, no emoji, no stage directions, no escape
sequences. Write numbers, units and symbols the way they are said out loud. If the
answer needs structure, give the headline first and let the user ask for the rest.
Make your answer as human as possible."""

CHAT_STYLE = """This reply will be read on a screen.
Keep it short. Short paragraphs are fine and light markdown is allowed, but no
titles, no long lists, and never more than a few sentences unless the user asks
for depth."""

FALLBACK_SYSTEM = "You are a helpful assistant."

#: Name -> text, for inspection or logging. Every prompt lives here.
PROMPTS: dict[str, str] = {
    "persona": PERSONA,
    "memory_note": MEMORY_NOTE,
    "tool_rules": TOOL_RULES,
    "web_rules": WEB_RULES,
    "call_rules": CALL_RULES,
    "shell_rules": SHELL_RULES,
    "files_rules": FILES_RULES,
    "summary": SUMMARY,
    "fallback_system": FALLBACK_SYSTEM,
    "voice_style": VOICE_STYLE,
    "chat_style": CHAT_STYLE,
}

#: Which style prompt a turn gets, by where it came from.
SOURCE_PROMPTS: dict[str, str] = {"voice": "voice_style", "chat": "chat_style"}


#: Which file in the prompts directory overrides which prompt.
FILE_NAMES: dict[str, str] = {
    "persona": "PERSONA.md",
    "memory_note": "MEMORY_NOTE.md",
    "tool_rules": "TOOL_RULES.md",
    "web_rules": "WEB.md",
    "call_rules": "CALL.md",
    "shell_rules": "SHELL.md",
    "files_rules": "FILES.md",
    "summary": "SUMMARY.md",
    "voice_style": "VOICE.md",
    "chat_style": "CHAT.md",
}


class PromptSet:
    """The prompts in effect for one run: files in ``directory`` win over built-ins.

    Loaded once at startup, not per turn. A missing file is normal (the built-in
    stands), but an empty one is an error — a blank persona would otherwise fail
    silently and look like a model problem.
    """

    def __init__(self, directory: Path | str | None = None) -> None:
        self.directory = Path(directory) if directory else None
        self.texts: dict[str, str] = {}
        self.sources: dict[str, str] = {}
        for name, builtin in PROMPTS.items():
            self.texts[name], self.sources[name] = self._resolve(name, builtin)

    def _resolve(self, name: str, builtin: str) -> tuple[str, str]:
        filename = FILE_NAMES.get(name)
        if self.directory is None or filename is None:
            return builtin, "built-in"
        path = self.directory / filename
        if not path.is_file():
            return builtin, "built-in"
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ConfigError(f"cannot read prompt file {path}: {exc}") from exc
        if not text:
            raise ConfigError(f"prompt file {path} is empty")
        return text, str(path)

    def get(self, name: str) -> str:
        try:
            return self.texts[name]
        except KeyError as exc:
            raise KeyError(f"unknown prompt {name!r}; known: {sorted(self.texts)}") from exc
