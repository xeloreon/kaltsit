"""The terminal console behind ``make run``: one prompt, runtime commands.

Commands work with or without the leading slash. ``chat`` and ``call`` hand the
terminal to Kal'tsit until Ctrl+C brings you back here. Input and output are
injected so the command handling tests without a terminal.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from kaltsit.utils.errors import KaltsitError

log = logging.getLogger(__name__)

HELP = """commands:
  /chat     typed chat with Kal'tsit (Ctrl+C to come back)
  /call     voice call on this device: mic in, speakers out (Ctrl+C to hang up)
  /memory   memory size: turns, chars, summary, archive
  /config   the effective configuration, secrets masked
  /help     this list
  /quit     stop everything (Discord bot included)"""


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

    def run(self) -> None:
        self.write("Kal'tsit is running. Type /help for commands.")
        while True:
            try:
                line = self.read("kaltsit> ").strip()
            except EOFError:
                return
            except KeyboardInterrupt:
                # Easy to hit right after leaving a chat; quitting must be deliberate.
                self.write("\n(type /quit to exit)")
                continue
            if not line:
                continue
            command = line.lstrip("/").split()[0].lower()
            if command in ("quit", "exit"):
                return
            handler = {
                "chat": self.chat,
                "call": self.call,
                "memory": lambda: self.write(self.memory_report().rstrip()),
                "config": lambda: self.write(self.config_report().rstrip()),
                "help": lambda: self.write(HELP),
            }.get(command)
            if handler is None:
                self.write(f"unknown command {line!r}; /help lists them")
                continue
            handler()

    def chat(self) -> None:
        self.write("chatting with Kal'tsit — Ctrl+C to go back")
        while True:
            try:
                text = self.read("you> ").strip()
                if not text:
                    continue
                reply = self.agent.respond(text, source="chat")
            except (KeyboardInterrupt, EOFError):
                self.write("")
                return
            except KaltsitError as exc:
                self.write(f"error: {exc}")
                continue
            self.write(f"Kal'tsit> {reply}")

    def call(self) -> None:
        if self._call is None:
            try:
                self._call = self.build_call()
            except KaltsitError as exc:
                self.write(f"call unavailable: {exc}")
                return
        self.write("call started — talk, Ctrl+C to hang up")
        self._call.run()  # returns on Ctrl+C
