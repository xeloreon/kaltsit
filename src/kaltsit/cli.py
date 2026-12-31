"""Command-line entry point: argument parsing and object wiring only."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
from dataclasses import replace
from logging.handlers import RotatingFileHandler

from kaltsit import __version__, gateways, processes
from kaltsit.brain.agent import build_agent
from kaltsit.config import BRAIN_ENGINES, LOG_FILE, Config, describe, ensure_config_home
from kaltsit.gateways import GATEWAYS
from kaltsit.utils.errors import AudioError, KaltsitError

log = logging.getLogger(__name__)


HELP = """\
Kal'tsit: a voice and text AI companion.

usage: kaltsit [flags] [command]

commands:
  (none)                    open the console: /chat, /call, /memory, /config, /help, /quit
  gateway                   list the gateways and whether each is running
  gateway discord start     start the Discord bot in the background
  gateway discord stop      stop the background Discord bot
  tools                     list the tools you can set up
  tools setup web           set up web search (KEENABLE_API_KEY; optional)
  skills install NAME       install a skill that needs its own CLI (google-workspace)
  restart                   restart every running Kal'tsit (gateways and open consoles)
  update                    install the newest release, then restart
  logs                      print the last 100 log lines
  logs -f                   follow the log live (Ctrl+C to stop)

flags:
  --engine NAME             brain engine for this run: gemma, claude, openrouter, opencode
  --config PATH             read an extra TOML config file
  --memory-stats            print the memory size and exit
  -v, --verbose             show debug logs in the terminal too
  --version                 print the version
  -h, --help                show this help

config: ~/.config/kaltsit/.env    log: ~/.local/state/kaltsit/kaltsit.log
"""


class _Help(argparse.Action):
    """``-h`` anywhere prints the one help page above."""

    def __init__(self, option_strings, dest=argparse.SUPPRESS, **kwargs):
        super().__init__(option_strings, dest, nargs=0, default=argparse.SUPPRESS, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        print(HELP, end="")
        parser.exit()


def build_parser() -> argparse.ArgumentParser:
    usage = "kaltsit [flags] [command]   (kaltsit -h for the list)"
    parser = argparse.ArgumentParser(prog="kaltsit", usage=usage, add_help=False)
    parser.add_argument("-h", "--help", action=_Help)
    parser.add_argument("--engine", choices=BRAIN_ENGINES)
    parser.add_argument("--config", metavar="PATH")
    parser.add_argument("--memory-stats", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command")
    for name in ("restart", "update"):
        commands.add_parser(name, usage=usage, add_help=False).add_argument(
            "-h", "--help", action=_Help
        )
    logs = commands.add_parser("logs", usage=usage, add_help=False)
    logs.add_argument("-h", "--help", action=_Help)
    logs.add_argument("-f", "--follow", action="store_true")
    gateway = commands.add_parser("gateway", usage=usage, add_help=False)
    gateway.add_argument("-h", "--help", action=_Help)
    gateway.add_argument("name", nargs="?", choices=GATEWAYS)
    # `run` is what `start` launches in the background; it is not for typing.
    gateway.add_argument("action", nargs="?", choices=("start", "stop", "run"))
    tools = commands.add_parser("tools", usage=usage, add_help=False)
    tools.add_argument("-h", "--help", action=_Help)
    tools.add_argument("action", nargs="?", choices=("setup",))
    tools.add_argument("name", nargs="?")
    skills = commands.add_parser("skills", usage=usage, add_help=False)
    skills.add_argument("-h", "--help", action=_Help)
    skills.add_argument("action", nargs="?", choices=("install",))
    skills.add_argument("name", nargs="?")
    return parser


def show_logs(follow_live: bool) -> int:
    """``kaltsit logs [-f]``; needs no config, so it works when the .env is broken."""
    from kaltsit.utils import logs

    if not LOG_FILE.is_file():
        print(f"no log yet at {LOG_FILE}", file=sys.stderr)
        return 1
    write = sys.stdout.write
    if follow_live:
        logs.follow(LOG_FILE, lambda line: (write(line), sys.stdout.flush()))
    else:
        logs.tail(LOG_FILE, write)
    return 0


def gateway_command(args: argparse.Namespace) -> int:
    """``kaltsit gateway [<name> start|stop]``; ``run`` is handled in ``main``."""
    if args.name is None:
        print("\n".join(gateways.status_lines()))
        return 0
    if args.action not in ("start", "stop"):
        print(f"usage: kaltsit gateway {args.name} start|stop", file=sys.stderr)
        return 2
    if args.action == "start":
        flags = [*(["--engine", args.engine] if args.engine else [])]
        flags += ["--config", args.config] if args.config else []
        ok, message = gateways.start(args.name, flags)
    else:
        ok, message = gateways.stop(args.name)
    print(message, file=sys.stdout if ok else sys.stderr)
    return 0 if ok else 1


def tools_command(args: argparse.Namespace) -> int:
    """``kaltsit tools [setup <name>]``; no config load, the .env may be broken."""
    from kaltsit import tool_setup

    if args.action is None:
        print("\n".join(tool_setup.list_lines()))
        return 0
    if args.name is None:
        print("usage: kaltsit tools setup <web>", file=sys.stderr)
        return 2
    ensure_config_home()
    return tool_setup.setup(args.name)


def _interrupt(signum: int, frame: object) -> None:
    """Turn SIGTERM into KeyboardInterrupt so an interactive command can cancel cleanly."""
    raise KeyboardInterrupt


def skills_command(args: argparse.Namespace) -> int:
    """``kaltsit skills install <name>``; interactive in the terminal (gwscli sign-in)."""
    from kaltsit import skill_setup

    if args.action != "install" or args.name is None:
        print("usage: kaltsit skills install <google-workspace>", file=sys.stderr)
        return 2
    ensure_config_home()
    try:
        previous = signal.signal(signal.SIGTERM, _interrupt)
    except ValueError:  # not the main thread
        previous = None
    try:
        return skill_setup.install(args.name)
    except KeyboardInterrupt:
        print("\ncancelled.", file=sys.stderr)
        return 130
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)


def configure_logging(verbose: bool, level: str = "INFO") -> None:
    """The log file gets ``level`` and up; the terminal warnings and up, or all with -v."""
    LOG_FILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # The log holds what users said and what she ran, so keep it private.
    LOG_FILE.touch(mode=0o600)
    to_file = RotatingFileHandler(LOG_FILE, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    to_file.setLevel(getattr(logging, level.upper(), logging.INFO))
    to_file.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
    )
    to_terminal = logging.StreamHandler()
    to_terminal.setLevel(logging.DEBUG if verbose else logging.WARNING)
    to_terminal.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    )
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.addHandler(to_file)
    root.addHandler(to_terminal)
    # Library chatter (every HTTP connection, every Discord gateway event) would
    # bury our own lines and rotate them out within minutes.
    for noisy in ("urllib3", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("discord").setLevel(logging.INFO)


def memory_report(path) -> str:
    """Human-readable size report for one turn file."""
    from kaltsit.brain.store import TurnStore

    stats = TurnStore(path).stats()
    return (
        f"{path}\n"
        f"  turns         {stats['turns']}\n"
        f"  message chars {stats['message_chars']:,}\n"
        f"  summary chars {stats['summary_chars']:,}\n"
        f"  file          {stats['file_bytes']:,} bytes / {stats['file_chars']:,} chars\n"
        f"  archive       {stats['archive_bytes']:,} bytes\n"
    )


def _install_sigterm_handler() -> None:
    """SIGTERM (``kill``, systemd) shuts everything down like ``/quit``.

    It raises SystemExit, not KeyboardInterrupt: the console treats Ctrl+C as "go
    back to the prompt", but a TERM must end the process. Unwinding still closes an
    open mic stream. ``gateway <name> stop`` relies on it too.
    """

    def handler(signum, frame):  # pragma: no cover - signal path
        log.info("SIGTERM: shutting down")
        raise SystemExit(0)

    try:
        signal.signal(signal.SIGTERM, handler)
    except ValueError:  # not main thread (e.g. tests)
        pass


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "logs":
        return show_logs(args.follow)
    if args.command == "restart":
        print("\n".join(processes.restart_all()))
        return 0
    if args.command == "update":
        from kaltsit.update import update

        return update()
    if args.command == "gateway" and args.action != "run":
        return gateway_command(args)
    if args.command == "tools":
        return tools_command(args)
    if args.command == "skills":
        return skills_command(args)

    for path in ensure_config_home():
        hint = (
            "put your API keys and settings there"
            if path.name == ".env"
            else "edit it to change her"
        )
        print(f"created {path}: {hint}", file=sys.stderr)

    try:
        config = Config.from_env(config_path=args.config)
    except KaltsitError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    if args.memory_stats:
        print(memory_report(config.memory_path), end="")
        return 0

    configure_logging(args.verbose, config.log_level)
    if args.engine:
        config = replace(config, brain=replace(config.brain, engine=args.engine))

    if args.command == "gateway":
        return run_gateway(args.name, config)
    return run_console(config)


def run_gateway(name: str, config: Config) -> int:
    """The gateway in the foreground: what ``gateway <name> start`` runs detached."""
    from kaltsit.discord_gateway.bot import run

    _install_sigterm_handler()
    log.info("%s gateway: starting (pid %d)", name, os.getpid())
    try:
        run(config)
    except KaltsitError as exc:
        log.error("%s gateway failed: %s", name, exc)
        print(f"{name} gateway failed: {exc}", file=sys.stderr)
        return 1
    log.info("%s gateway: stopped", name)
    return 0


def build_call_pipeline(config: Config, agent):
    """The local voice call: mic -> STT -> agent -> TTS -> speakers."""
    # Heavy imports happen only on the voice path, so text and the console stay fast.
    try:
        from kaltsit.local_gateway.capture import Microphone
        from kaltsit.local_gateway.playback import Speaker
    except (ImportError, OSError) as exc:
        # sounddevice raises OSError at import when the PortAudio library is missing.
        raise AudioError(
            f"no audio stack ({exc}); install PortAudio (Debian/Ubuntu: apt install libportaudio2)"
        ) from exc
    from kaltsit.local_gateway.pipeline import Pipeline
    from kaltsit.stt import build_stt
    from kaltsit.tts import build_tts

    return Pipeline(
        mic=Microphone(config.audio),
        stt=build_stt(config),
        agent=agent,
        tts=build_tts(config),
        speaker=Speaker(config.audio.output_device),
        config=config,
    )


def run_console(config: Config) -> int:
    """``kaltsit`` with no command: the terminal console."""
    from kaltsit.console import Console

    try:
        agent = build_agent(config)
    except KaltsitError as exc:
        print(f"startup failed: {exc}", file=sys.stderr)
        return 1

    _install_sigterm_handler()
    console = Console(
        agent,
        memory_report=lambda: memory_report(config.memory_path),
        config_report=lambda: describe(config),
        build_call=lambda: build_call_pipeline(config, agent),
    )
    signal.signal(processes.RESTART_SIGNAL, lambda signum, frame: console.request_restart())
    entry = processes.register_console()
    from kaltsit import scheduler as schedules
    from kaltsit.brain.shell import with_approver

    def deliver(job: schedules.Job) -> None:
        with schedules.use_target(job.target):
            reply = with_approver(console.approve, agent.respond, job.what, source="chat")
        console.write(f"\n[scheduled {job.when.strftime('%Y-%m-%d %H:%M')}] {reply}")

    worker = schedules.Worker("console", deliver)
    worker.start()
    try:
        restart = console.run()
    finally:
        worker.stop()
        entry.unlink(missing_ok=True)
    if restart:
        _restart_in_place()
    return 0


def _restart_in_place() -> None:
    """Become a fresh Kal'tsit in this terminal: same pid, current .env and binary."""
    log.info("console: restarting (pid %d)", os.getpid())
    logging.shutdown()
    command = [*gateways.self_command(), *sys.argv[1:]]
    # A PyInstaller binary must unpack itself afresh, not reuse this run's folder.
    os.execve(command[0], command, {**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"})


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
