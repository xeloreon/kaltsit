"""The terminal console behind ``make run``: one prompt, runtime commands.

Commands work with or without the leading slash. ``chat`` and ``call`` hand the
terminal to Kal'tsit until Ctrl+C brings you back here. Input and output are
injected so the command handling tests without a terminal.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from kaltsit.brain.shell import with_approver
from kaltsit.utils.errors import KaltsitError

log = logging.getLogger(__name__)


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
                "stop everything (Discord bot included); also /exit or Ctrl+C here",
            ),
        }

    def help(self) -> str:
        lines = [f"  /{name:<8} {text}" for name, (_, text) in self.commands.items()]
        return "commands:\n" + "\n".join(lines)

    def run(self) -> None:
        self.write("Kal'tsit is running. Type /help for commands.")
        while True:
            try:
                line = self.read("kaltsit> ").strip()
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
        self.write("chatting with Kal'tsit — Ctrl+C to go back")
        while True:
            try:
                text = self.read("you> ").strip()
                if not text:
                    continue
                reply = with_approver(self.approve, self.agent.respond, text, source="chat")
            except (KeyboardInterrupt, EOFError):
                self.write("")
                return
            except KaltsitError as exc:
                self.write(f"error: {exc}")
                continue
            self.write(f"Kal'tsit> {reply}")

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
        self._call.run()  # returns on Ctrl+C
