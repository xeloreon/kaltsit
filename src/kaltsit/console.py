"""The terminal console (``kaltsit`` / ``make run``): one prompt, runtime commands.

Commands work with or without the leading slash. ``chat`` and ``call`` hand the
terminal to Kal'tsit until Ctrl+C brings you back here. Input and output are
injected so the command handling tests without a terminal.
"""

from __future__ import annotations

import logging
import shlex
from collections.abc import Callable
from pathlib import Path
from typing import Any

from kaltsit import scheduler as schedules
from kaltsit.brain.attachment_limits import MAX_FILES
from kaltsit.brain.documents import Document, is_pdf_name, load_pdf
from kaltsit.brain.images import Image, load_image
from kaltsit.brain.shell import with_approver
from kaltsit.utils.errors import KaltsitError

log = logging.getLogger(__name__)


class RestartRequested(Exception):
    """Raised at a prompt once ``kaltsit restart`` has asked this console to restart."""


class Console:
    def __init__(
        self,
        agent: Any,
        *,
        memory_report: Callable[[], str],
        config_report: Callable[[], str],
        build_call: Callable[[], Any],
        read: Callable[[str], str] = input,
        write: Callable[[str], None] = print,
    ) -> None:
        self.agent = agent
        self.memory_report = memory_report
        self.config_report = config_report
        self.build_call = build_call
        self.read = read
        self.write = write
        self._call: Any = None
        self.restart_pending = False
        self._at_prompt = False
        self._in_call = False
        #: name -> (handler, help line); /help is generated from this table.
        self.commands: dict[str, tuple[Callable[[], None], str]] = {
            "chat": (self.chat, "typed chat with Kal'tsit (Ctrl+C to come back)"),
            "call": (
                self.call,
                "voice call on this device: mic in, speakers out (Ctrl+C to hang up)",
            ),
            "memory": (
                lambda: self.write(self.memory_report().rstrip()),
                "memory size: turns, chars, summary, archive",
            ),
            "config": (
                lambda: self.write(self.config_report().rstrip()),
                "the effective configuration, secrets masked",
            ),
            "help": (lambda: self.write(self.help()), "this list"),
            "quit": (
                lambda: None,
                "close the console; also /exit or Ctrl+C here",
            ),
        }

    def help(self) -> str:
        lines = [f"  /{name:<8} {text}" for name, (_, text) in self.commands.items()]
        return "commands:\n" + "\n".join(lines)

    def request_restart(self) -> None:
        """``kaltsit restart`` asked (SIGUSR1): restart now if idle, else after the turn.

        Raising is only safe while waiting at a prompt; mid-turn (or mid-call) the
        flag is picked up at the next prompt, so no reply is cut off.
        """
        self.restart_pending = True
        if self._at_prompt:
            raise RestartRequested
        if self._in_call:
            self.write("\nrestart requested: Kal'tsit restarts when you hang up")

    def prompt(self, text: str) -> str:
        # Set before the check, so a signal landing in between still raises.
        self._at_prompt = True
        try:
            if self.restart_pending:
                raise RestartRequested
            return self.read(text)
        finally:
            self._at_prompt = False

    def run(self) -> bool:
        """The prompt loop; True when it ended because a restart was requested."""
        self.write("Kal'tsit is running. Type /help for commands.")
        try:
            self._loop()
        except RestartRequested:
            self.write("\nrestarting...")
            return True
        return False

    def _loop(self) -> None:
        while True:
            try:
                line = self.prompt("kaltsit> ").strip()
            except (EOFError, KeyboardInterrupt):
                # Ctrl+D / Ctrl+C at the prompt quit; inside /chat and /call, Ctrl+C
                # only comes back here.
                self.write("")
                return
            if not line:
                continue
            command = line.lstrip("/").split()[0].lower()
            if command in ("quit", "exit"):
                return
            entry = self.commands.get(command)
            if entry is None:
                self.write(f"unknown command {line!r}; /help lists them")
                continue
            entry[0]()

    def chat(self) -> None:
        self.write(
            "chatting with Kal'tsit — Ctrl+C to go back; /attach <path> adds an image or PDF"
        )
        attached: list[Image] = []
        docs: list[Document] = []
        while True:
            try:
                text = self.prompt("you> ").strip()
                if text.split(maxsplit=1)[:1] == ["/attach"]:
                    self._attach(text, attached, docs)
                    continue
                if not text and not attached and not docs:
                    continue
                extra: dict[str, Any] = {}
                if attached:
                    extra["images"] = attached
                if docs:
                    extra["documents"] = docs
                with schedules.use_target(schedules.Target(kind="console")):
                    reply = with_approver(
                        self.approve, self.agent.respond, text, source="chat", **extra
                    )
                attached = []
                docs = []
            except (KeyboardInterrupt, EOFError):
                self.write("")
                return
            except KaltsitError as exc:
                self.write(f"error: {exc}")
                continue
            self.write(f"Kal'tsit> {reply}")

    def _attach(self, line: str, images: list[Image], documents: list[Document]) -> None:
        """``/attach <path> [<path>...]``: images or PDFs for the next chat line."""
        try:
            paths = shlex.split(line)[1:]
        except ValueError as exc:
            self.write(f"error: {exc}")
            return
        if not paths:
            self.write("usage: /attach <image or PDF path>")
            return
        for raw in paths:
            path = Path(raw).expanduser()
            if len(images) + len(documents) >= MAX_FILES:
                self.write(f"error: at most {MAX_FILES} files per line")
                continue
            try:
                if is_pdf_name(path.name):
                    document = load_pdf(path)
                    documents.append(document)
                    self.write(
                        f"attached {document.name} (PDF, {len(document.text)} characters of text)"
                    )
                else:
                    image = load_image(path)
                    images.append(image)
                    self.write(f"attached {image.name} ({image.media_type})")
            except KaltsitError as exc:
                self.write(f"error: {exc}")

    def approve(self, command: str) -> bool:
        """Ask in the terminal before Kal'tsit runs a command; anything but y is no."""
        self.write(f"Kal'tsit wants to run:\n    {command}")
        try:
            answer = self.read("run it? [y/N] ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            answer = ""
        return answer in ("y", "yes")

    def call(self) -> None:
        if self._call is None:
            try:
                self._call = self.build_call()
            except KaltsitError as exc:
                log.error("call unavailable: %s", exc)
                self.write(f"call unavailable: {exc}")
                return
        self.write("call started — talk, Ctrl+C to hang up")
        self._in_call = True
        try:
            self._call.run()  # returns on Ctrl+C
        finally:
            self._in_call = False
