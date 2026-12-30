"""``kaltsit tools``: list and set up the optional integrations.

One setup today: ``web`` (``KEENABLE_API_KEY``; optional, web search works
keyless). Everything is interactive in the terminal; ``read`` and ``write`` are
injectable for tests.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from kaltsit import config

Read = Callable[[str], str]
Write = Callable[[str], None]

#: ``kaltsit tools setup <name>`` names and their spelling variants.
ALIASES = {
    "web": "web",
    "web-search": "web",
    "websearch": "web",
    "web_search": "web",
}


def _home() -> Path:
    return config.CONFIG_HOME


def _env_path() -> Path:
    return _home() / ".env"


def _read_env() -> dict[str, str]:
    return config.load_dotenv(_env_path(), {})


def list_lines() -> list[str]:
    """One line per settable tool: its name, whether it is set up, what it needs."""
    env = _read_env()
    web = "key set" if env.get("KEENABLE_API_KEY") else "keyless (works; a key raises limits)"
    return [f"{'web':<10}web search: {web}  (KEENABLE_API_KEY)"]


def set_env_value(path: Path, key: str, value: str) -> None:
    """Set ``key=value`` in a .env: replace its line if present, else append one."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    for index, line in enumerate(lines):
        name, sep, _ = line.partition("=")
        if sep and name.strip() == key:
            lines[index] = f"{key}={value}"
            break
    else:
        lines.append(f"{key}={value}")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def setup(name: str, read: Read = input, write: Write = print) -> int:
    """Run the setup for one tool name; exit status 0 ok, 1 incomplete, 2 unknown."""
    canonical = ALIASES.get(name.strip().lower())
    if canonical is None:
        write(f"error: unknown tool {name!r}; available: web")
        return 2
    return setup_web(read, write)


def setup_web(read: Read = input, write: Write = print) -> int:
    env = _read_env()
    if env.get("KEENABLE_API_KEY"):
        write("KEENABLE_API_KEY is already set in .env.")
        prompt = "New KEENABLE_API_KEY (Enter keeps it): "
    else:
        write("Web search works without a key; KEENABLE_API_KEY (from Keenable) raises the limits.")
        prompt = "KEENABLE_API_KEY (Enter to skip): "
    value = read(prompt).strip()
    if value:
        set_env_value(_env_path(), "KEENABLE_API_KEY", value)
        write(f"saved KEENABLE_API_KEY to {_env_path()}; run `kaltsit restart` to load it.")
    elif env.get("KEENABLE_API_KEY"):
        write("kept the existing key.")
    else:
        write("no key saved; web search stays keyless.")
    return 0
