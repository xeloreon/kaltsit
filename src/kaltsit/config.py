"""The single source of truth for every setting.

One declarative table (`SETTINGS`) holds, for each setting:
    section, key, environment variable, default, type

Everything else is derived from it:

* ``.env.example`` — generated reference of every env var (``python -m kaltsit.config --write``)
* ``Config.from_env()`` — resolution and coercion
* ``/config`` in the console — effective values, secrets masked

Precedence, highest first:

    process environment  >  .env file  >  optional TOML  >  SETTINGS defaults

Everything the user configures lives in one folder, ``~/.config/kaltsit/``: the
``.env``, ``PERSONA.md`` and ``MEMORY.md`` (and an optional ``config.toml``). The
installed binary and ``make run`` both read it; ``ensure_config_home()`` creates it
on first run, with a template ``.env`` and copies of the default ``PERSONA.md`` and
``MEMORY.md`` to edit. Memory lives in ``~/.local/share/kaltsit/``.

The TOML layer is opt-in (``--config PATH``, ``KALTSIT_CONFIG``, or
``config.toml`` in the config folder). Relative paths resolve against the config
folder. Secrets are env-only and are ignored in TOML.
"""

from __future__ import annotations

import json
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kaltsit.brain import prompts
from kaltsit.utils.errors import ConfigError

#: The repo checkout; only the ``.env.example`` generator writes here.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
#: The user's config folder: ``.env``, ``PERSONA.md``, ``MEMORY.md``.
CONFIG_HOME = Path.home() / ".config" / "kaltsit"
#: Default home of the memory files.
DATA_HOME = Path.home() / ".local" / "share" / "kaltsit"
#: Runtime state: the log and the background gateways' pid files.
STATE_HOME = Path.home() / ".local" / "state" / "kaltsit"
#: The log, rotated: ``LOG_LEVEL`` and up; the terminal shows only warnings and up.
LOG_FILE = STATE_HOME / "kaltsit.log"
CONFIG_PATH_ENV = "KALTSIT_CONFIG"

BRAIN_ENGINES = ("gemma", "claude", "openrouter", "opencode")
#: How hard the model thinks before answering; ``default`` sends nothing and leaves
#: it to the model, ``none`` turns thinking off where the model allows it.
BRAIN_REASONING_LEVELS = ("default", "none", "minimal", "low", "medium", "high", "xhigh", "max")
COMMAND_APPROVALS = ("ask", "auto")
#: Speech engines live in ``kaltsit.stt.ENGINES`` / ``kaltsit.tts.ENGINES`` and
#: must be listed here too.
STT_ENGINES = ("elevenlabs",)
TTS_ENGINES = ("elevenlabs",)

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


@dataclass(frozen=True)
class Setting:
    """One knob: where it lives, how it is overridden, what it defaults to."""

    section: str
    key: str
    env: str
    default: Any
    kind: str
    secret: bool = False
    #: False keeps it out of the first-run ``~/.config/kaltsit/.env`` (it stays in
    #: the developer's ``.env.example``); it still works when set.
    in_template: bool = True


#: Every setting, in documentation order. This is the reference table.
SETTINGS: tuple[Setting, ...] = (
    # -- audio -------------------------------------------------------------
    Setting("audio", "sample_rate", "SAMPLE_RATE", 16000, "int"),
    Setting("audio", "channels", "CHANNELS", 1, "int"),
    Setting("audio", "chunk_duration", "CHUNK_DURATION", 0.1, "float"),
    Setting("audio", "silence_threshold", "SILENCE_THRESHOLD", 0.009, "float"),
    Setting("audio", "silence_duration", "SILENCE_DURATION", 1.8, "float"),
    Setting("audio", "idle_timeout", "IDLE_TIMEOUT", 30.0, "float"),
    Setting("audio", "max_speech_duration", "MAX_SPEECH_DURATION", 30.0, "float"),
    Setting("audio", "warmup_duration", "WARMUP_DURATION", 2.0, "float"),
    Setting("audio", "min_speech_duration", "MIN_SPEECH_DURATION", 0.2, "float"),
    Setting("audio", "input_device", "AUDIO_INPUT_DEVICE", "", "str"),
    Setting("audio", "output_device", "AUDIO_OUTPUT_DEVICE", "", "str"),
    # -- stt ---------------------------------------------------------------
    Setting("stt", "engine", "STT_ENGINE", "elevenlabs", "str"),
    Setting("stt", "model", "STT_MODEL", "scribe_v1", "str"),
    Setting("stt", "api_key", "STT_API_KEY", "", "str", secret=True),
    # -- tts ---------------------------------------------------------------
    Setting("tts", "engine", "TTS_ENGINE", "elevenlabs", "str"),
    Setting("tts", "pipelined", "TTS_PIPELINED", True, "bool"),
    Setting("tts", "voice_id", "TTS_VOICE_ID", "", "str"),
    Setting("tts", "model", "TTS_MODEL", "eleven_multilingual_v2", "str"),
    Setting("tts", "api_key", "TTS_API_KEY", "", "str", secret=True),
    # -- memory ------------------------------------------------------------
    Setting("memory", "keep_turns", "MEMORY_KEEP_TURNS", 8, "int"),
    Setting("memory", "summary_at_chars", "MEMORY_SUMMARY_AT_CHARS", 24000, "int"),
    # -- brain -------------------------------------------------------------
    Setting(
        "brain",
        "engine",
        "BRAIN_ENGINE",
        "gemma",
        "str",
    ),
    Setting("brain", "model", "BRAIN_MODEL", "", "str"),
    Setting("brain", "base_url", "BRAIN_BASE_URL", "", "str"),
    Setting("brain", "max_tokens", "BRAIN_MAX_TOKENS", 1024, "int"),
    Setting("brain", "tool_calls", "BRAIN_TOOL_CALLS", 3, "int"),
    Setting("brain", "reasoning", "BRAIN_REASONING", "default", "str"),
    Setting("brain", "timeout", "BRAIN_TIMEOUT", 60.0, "float"),
    # -- web search --------------------------------------------------------
    Setting("web", "api_key", "KEENABLE_API_KEY", "", "str", secret=True),
    # -- files -------------------------------------------------------------
    Setting("files", "roots", "FILES_ROOTS", "~", "str"),
    # -- shell commands ----------------------------------------------------
    Setting("command", "approval", "COMMAND_APPROVAL", "ask", "str"),
    Setting("command", "timeout", "COMMAND_TIMEOUT", 60.0, "float"),
    Setting("command", "approver_id", "COMMAND_APPROVER_ID", 0, "int"),
    # -- discord -----------------------------------------------------------
    Setting("discord", "channel_id", "DISCORD_CHANNEL_ID", 0, "int"),
    Setting("discord", "allowed_users", "DISCORD_ALLOWED_USERS", "", "str"),
    Setting("discord", "voice_channel_id", "DISCORD_VOICE_CHANNEL_ID", 0, "int"),
    # -- secrets (env only) ------------------------------------------------
    Setting("brain", "api_key", "BRAIN_API_KEY", "", "str", secret=True),
    Setting("discord", "token", "DISCORD_TOKEN", "", "str", secret=True),
    # -- general -----------------------------------------------------------
    Setting("general", "timezone", "TIMEZONE", "", "str"),
    Setting("general", "log_level", "LOG_LEVEL", "INFO", "str", in_template=False),
    Setting("general", "data_dir", "DATA_DIR", DATA_HOME, "path"),
)

#: Sections that map to a dataclass. ``general`` maps to Config fields.
DATA_SECTIONS = ("audio", "stt", "tts", "memory", "brain", "discord", "web", "files", "command")
SECTIONS = (*DATA_SECTIONS, "general")


# --------------------------------------------------------------------------
# Dataclasses
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int
    channels: int
    chunk_duration: float
    silence_threshold: float
    silence_duration: float
    idle_timeout: float
    max_speech_duration: float
    warmup_duration: float
    min_speech_duration: float
    input_device: str = ""
    output_device: str = ""


@dataclass(frozen=True)
class SttConfig:
    engine: str
    model: str = "scribe_v1"
    api_key: str = ""

    def require_api_key(self) -> str:
        """Credential for API-based engines; names the env var when missing."""
        if not self.api_key:
            raise ConfigError("STT_API_KEY is required for an API-based stt engine")
        return self.api_key


@dataclass(frozen=True)
class TtsConfig:
    engine: str
    pipelined: bool
    api_key: str = ""
    model: str = "eleven_multilingual_v2"
    voice_id: str = ""

    def require_api_key(self) -> str:
        """Credential for API-based engines; names the env var when missing."""
        if not self.api_key:
            raise ConfigError("TTS_API_KEY is required for an API-based tts engine")
        return self.api_key


@dataclass(frozen=True)
class MemoryConfig:
    keep_turns: int = 8
    summary_at_chars: int = 24000


@dataclass(frozen=True)
class WebConfig:
    """Web search: keyless works, a key raises the limits."""

    api_key: str = ""


@dataclass(frozen=True)
class FilesConfig:
    """Folders the read-only file tools may look into."""

    roots: str = "~"

    def root_paths(self) -> list[Path]:
        """Comma-separated folders, ``~`` expanded; empty means the home folder."""
        paths = [Path(part.strip()).expanduser() for part in self.roots.split(",") if part.strip()]
        return paths or [Path.home()]


@dataclass(frozen=True)
class CommandConfig:
    """Shell commands: ``ask`` waits for a yes, ``auto`` just runs.

    ``approver_id`` is the one Discord user whose typed yes counts.
    """

    approval: str = "ask"
    timeout: float = 60.0
    approver_id: int = 0


@dataclass(frozen=True)
class DiscordConfig:
    """Where the bot listens and who it answers."""

    token: str = ""
    channel_id: int = 0
    allowed_users: str = ""
    voice_channel_id: int = 0

    def allowed_ids(self) -> set[int]:
        """Comma-separated ids, empty meaning "anyone in the right place"."""
        parts = self.allowed_users.replace(",", " ").split()
        return {int(part) for part in parts if part.isdigit()}

    def require_token(self) -> str:
        if not self.token:
            raise ConfigError("DISCORD_TOKEN is required to run the Discord bot")
        return self.token


@dataclass(frozen=True)
class BrainConfig:
    engine: str
    model: str = ""
    base_url: str = ""
    max_tokens: int = 1024
    tool_calls: int = 3
    reasoning: str = "default"
    timeout: float = 60.0
    api_key: str = ""

    def require_api_key(self, engine: str) -> str:
        """Credential for API-based engines; names the env var when missing."""
        if not self.api_key:
            raise ConfigError(f"BRAIN_API_KEY is required when BRAIN_ENGINE={engine}")
        return self.api_key


@dataclass(frozen=True)
class Config:
    audio: AudioConfig
    stt: SttConfig
    tts: TtsConfig
    memory: MemoryConfig
    brain: BrainConfig
    discord: DiscordConfig
    web: WebConfig
    files: FilesConfig
    command: CommandConfig
    log_level: str
    timezone: str
    data_dir: Path
    #: Where ``.env``, ``PERSONA.md`` and ``MEMORY.md`` are read from.
    config_dir: Path = CONFIG_HOME

    @property
    def memory_path(self) -> Path:
        """The turn log; the rolling summary and recent turns live here."""
        return self.data_dir / "memory.jsonl"

    @property
    def memory_db(self) -> Path:
        """sqlite FTS index of topics and facts."""
        return self.data_dir / "memory.db"

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        load_env_file: bool = True,
        load_config_file: bool = True,
        config_path: str | Path | None = None,
    ) -> Config:
        values: dict[str, str] = dict(os.environ) if env is None else dict(env)
        if load_env_file:
            load_dotenv(CONFIG_HOME / ".env", values)

        toml_data: dict[str, Any] = {}
        if load_config_file:
            path = Path(config_path) if config_path else _config_path(values)
            toml_data = load_config_toml(path)

        resolved = {
            (setting.section, setting.key): _resolve(setting, values, toml_data)
            for setting in SETTINGS
        }

        _choice(resolved, "brain", "engine", BRAIN_ENGINES, "BRAIN_ENGINE")
        _choice(resolved, "brain", "reasoning", BRAIN_REASONING_LEVELS, "BRAIN_REASONING")
        _choice(resolved, "stt", "engine", STT_ENGINES, "STT_ENGINE")
        _choice(resolved, "tts", "engine", TTS_ENGINES, "TTS_ENGINE")
        _choice(resolved, "command", "approval", COMMAND_APPROVALS, "COMMAND_APPROVAL")

        return cls(
            audio=AudioConfig(**_section(resolved, "audio")),
            stt=SttConfig(**_section(resolved, "stt")),
            tts=TtsConfig(**_section(resolved, "tts")),
            memory=MemoryConfig(**_section(resolved, "memory")),
            brain=BrainConfig(**_section(resolved, "brain")),
            discord=DiscordConfig(**_section(resolved, "discord")),
            web=WebConfig(**_section(resolved, "web")),
            files=FilesConfig(**_section(resolved, "files")),
            command=CommandConfig(**_section(resolved, "command")),
            log_level=str(resolved[("general", "log_level")]),
            timezone=str(resolved[("general", "timezone")]),
            data_dir=resolved[("general", "data_dir")],
            config_dir=CONFIG_HOME,
        )


def _choice(
    resolved: dict[tuple[str, str], Any],
    section: str,
    key: str,
    allowed: tuple[str, ...],
    env: str,
) -> None:
    """Normalize a selector in place; reject names no registry knows about."""
    value = str(resolved[(section, key)]).strip().lower() or allowed[0]
    if value not in allowed:
        raise ConfigError(f"{env} / {section}.{key} must be one of {list(allowed)}, got {value!r}")
    resolved[(section, key)] = value


def _section(resolved: dict[tuple[str, str], Any], section: str) -> dict[str, Any]:
    return {
        setting.key: resolved[(section, setting.key)]
        for setting in SETTINGS
        if setting.section == section
    }


def default_config() -> Config:
    """Defaults only: no env, no .env, no config.toml."""
    return Config.from_env({}, load_env_file=False, load_config_file=False)


# --------------------------------------------------------------------------
# Resolution
# --------------------------------------------------------------------------
def _config_path(env: Mapping[str, str]) -> Path:
    override = str(env.get(CONFIG_PATH_ENV, "")).strip()
    return Path(override).expanduser() if override else CONFIG_HOME / "config.toml"


def _coerce(setting: Setting, raw: Any, origin: str) -> Any:
    kind = setting.kind
    label = f"{setting.env} ({setting.section}.{setting.key})"
    try:
        if kind == "str":
            return raw.strip() if isinstance(raw, str) else str(raw)
        if kind == "int":
            if isinstance(raw, bool):
                raise ValueError
            try:
                return int(raw)
            except (TypeError, ValueError):
                return int(float(raw))
        if kind == "float":
            if isinstance(raw, bool):
                raise ValueError
            return float(raw)
        if kind == "bool":
            if isinstance(raw, bool):
                return raw
            lowered = str(raw).strip().lower()
            if lowered in _TRUE:
                return True
            if lowered in _FALSE:
                return False
            raise ValueError
        if kind == "path":
            candidate = Path(str(raw)).expanduser()
            return candidate if candidate.is_absolute() else CONFIG_HOME / candidate
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{label} must be a valid {kind}, got {raw!r} from {origin}") from exc
    raise ConfigError(f"unknown kind {kind!r} for {label}")


def _resolve(setting: Setting, env: Mapping[str, str], toml_data: Mapping[str, Any]) -> Any:
    raw = env.get(setting.env)
    if raw is not None and str(raw).strip() != "":
        return _coerce(setting, raw, f"environment variable {setting.env}")

    if setting.secret:
        return setting.default

    section = toml_data.get(setting.section)
    if isinstance(section, Mapping) and setting.key in section:
        origin = f"{setting.section}.{setting.key} in config file"
        return _coerce(setting, section[setting.key], origin)

    return setting.default


def load_config_toml(path: Path) -> dict[str, Any]:
    """Read and validate a config file. Missing file means "use defaults"."""
    path = Path(path).expanduser()
    if not path.is_file():
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path} is not valid TOML: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a TOML table")

    known = {(setting.section, setting.key): setting for setting in SETTINGS}
    for section, body in data.items():
        if section not in SECTIONS:
            raise ConfigError(f"{path}: unknown section [{section}]")
        if not isinstance(body, dict):
            raise ConfigError(f"{path}: [{section}] must be a table")
        for key, value in body.items():
            setting = known.get((section, key))
            if setting is None:
                raise ConfigError(f"{path}: unknown key {section}.{key}")
            if setting.secret and str(value or "").strip():
                raise ConfigError(
                    f"{path}: {section}.{key} is a secret; set {setting.env} "
                    "in the environment or .env instead"
                )
    return data


def load_dotenv(path: Path, environ: dict[str, str]) -> dict[str, str]:
    """Load a minimal ``KEY=VALUE`` file into ``environ`` without overriding.

    Deliberately dependency-free: no python-dotenv, no shell quoting rules
    beyond stripping one layer of quotes.
    """
    if not path.is_file():
        return environ
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in environ:
            environ[key] = value
    return environ


# --------------------------------------------------------------------------
# Rendering / reference generation
# --------------------------------------------------------------------------
def _toml_value(value: Any) -> str:
    if isinstance(value, Path):
        try:
            value = "~/" + value.relative_to(Path.home()).as_posix()
        except ValueError:
            value = str(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    return json.dumps(str(value))


def render_toml() -> str:
    """A template for the optional TOML layer (``--toml``), from SETTINGS."""
    lines = [
        "# Kaltsit optional TOML layer: values here override the built-in defaults.",
        "# Environment variables and .env override this file. Precedence:",
        "#     process env  >  .env  >  this file  >  defaults",
        "#",
        "# Template printed by `python -m kaltsit.config --toml`; secrets are env-only.",
        "",
    ]
    for section in SECTIONS:
        lines.append(f"[{section}]")
        for setting in SETTINGS:
            if setting.section != section or setting.secret:
                continue
            value = _toml_value(setting.default)
            lines.append(f"{setting.key} = {value}  # env: {setting.env}")
        secrets = [s for s in SETTINGS if s.section == section and s.secret]
        if secrets:
            lines.append(f"# env only: {', '.join(s.env for s in secrets)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_env_example() -> str:
    """The developer's ``.env.example``: every setting, generated from SETTINGS."""
    return _render_env(
        "# Generated by `python -m kaltsit.config --write`; the development reference.",
        template_only=False,
    )


def render_user_env() -> str:
    """The first-run ``~/.config/kaltsit/.env``: settings with ``in_template`` only."""
    return _render_env("# Written by kaltsit on first run; edit it here.", template_only=True)


def _render_env(origin: str, *, template_only: bool) -> str:
    lines = ["# Kaltsit environment overrides.", origin, ""]
    for section in SECTIONS:
        lines.append(f"# --- {section} " + "-" * max(0, 60 - len(section)))
        for setting in SETTINGS:
            if setting.section != section or (template_only and not setting.in_template):
                continue
            value = "" if setting.secret else _toml_value(setting.default).strip('"')
            lines.append(f"{setting.env}={value}")
        lines.append("")
    lines.append("# Optional TOML layer (default: ~/.config/kaltsit/config.toml if it exists)")
    lines.append(f"# {CONFIG_PATH_ENV}=config.toml")
    return "\n".join(lines).rstrip() + "\n"


def describe(config: Config) -> str:
    """Effective configuration as TOML, with secrets masked."""
    lines = [f"# config folder: {config.config_dir}", f"# log file: {LOG_FILE}", ""]
    for section in SECTIONS:
        lines.append(f"[{section}]")
        for setting in SETTINGS:
            if setting.section != section:
                continue
            if setting.section == "general":
                value = getattr(config, setting.key)
            else:
                value = getattr(getattr(config, setting.section), setting.key)
            if setting.secret:
                value = "***" if value else ""
            lines.append(f"{setting.key} = {_toml_value(value)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def ensure_config_home() -> list[Path]:
    """Create whatever is missing in the config folder; returns the new files.

    That is a template ``.env`` (private, 0600, since the user puts their API keys
    in it), copies of the packaged ``PERSONA.md`` and ``MEMORY.md`` so the prompts
    she runs on are right there to edit, and a default ``attachments.json`` for the
    image/PDF size and count limits. Existing files are never touched.
    """
    CONFIG_HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
    created = []
    env_path = CONFIG_HOME / ".env"
    if not env_path.exists():
        env_path.touch(mode=0o600)
        env_path.write_text(render_user_env(), encoding="utf-8")
        created.append(env_path)
    for name in prompts.CONFIGURABLE:
        path = CONFIG_HOME / f"{name}.md"
        if not path.exists():
            path.write_text(prompts.packaged(name) + "\n", encoding="utf-8")
            created.append(path)
    from kaltsit.brain.attachment_limits import default_json

    attachments = CONFIG_HOME / "attachments.json"
    if not attachments.exists():
        attachments.write_text(default_json(), encoding="utf-8")
        created.append(attachments)
    return created


def write_reference_files(directory: Path | str = PROJECT_ROOT) -> Path:
    """Write ``.env.example`` from SETTINGS; returns its path."""
    env_path = Path(directory) / ".env.example"
    env_path.write_text(render_env_example(), encoding="utf-8")
    return env_path


if __name__ == "__main__":  # pragma: no cover - developer utility
    import argparse

    parser = argparse.ArgumentParser(prog="kaltsit.config", description=__doc__)
    parser.add_argument("--write", action="store_true", help="generate .env.example")
    parser.add_argument("--dir", default=str(PROJECT_ROOT), help="output directory")
    parser.add_argument("--toml", action="store_true", help="print a TOML-layer template to stdout")
    parser.add_argument("--env", action="store_true", help="print .env.example to stdout")
    args = parser.parse_args()

    if args.write:
        print(f"wrote {write_reference_files(args.dir)}")
    elif args.toml:
        print(render_toml(), end="")
    elif args.env:
        print(render_env_example(), end="")
    else:
        parser.print_help()
