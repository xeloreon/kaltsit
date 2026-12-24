"""Prompt loader. Each prompt is a ``.md`` file in this package, named for what it is.

The text lives only in those files; code asks for a prompt by name
(``prompts.get("SUMMARY")``). ``PERSONA`` and ``MEMORY`` are configurable: a file
of the same name in the Kal'tsit config folder (``KALTSIT_CONFIG_DIR``) wins.
``MEMORY`` has no packaged file, so without one in the config folder she has no
standing notes.
"""

from __future__ import annotations

from pathlib import Path

from kaltsit.utils.errors import ConfigError

PACKAGE_DIR = Path(__file__).resolve().parent

#: Prompts a file in the config folder may replace (or, for MEMORY, provide).
CONFIGURABLE = ("PERSONA", "MEMORY")
#: Configurable prompts that may be missing or empty: the user's own notes.
OPTIONAL = ("MEMORY",)


def packaged(name: str) -> str:
    """The text of ``<name>.md`` in this package."""
    path = PACKAGE_DIR / f"{name}.md"
    if not path.is_file():
        raise KeyError(f"no prompt {name!r} (looked for {path})")
    return path.read_text(encoding="utf-8").strip()


class PromptSet:
    """The prompts for one run, each read once and kept.

    The configurable ones are read up front, so a broken config file fails at
    startup rather than mid-turn. An empty one is an error — a blank persona would
    otherwise fail silently and look like a model problem — except ``MEMORY``.
    """

    def __init__(self, config_dir: Path | str | None = None) -> None:
        self.config_dir = Path(config_dir) if config_dir else None
        self.texts: dict[str, str] = {}
        #: Name -> the file it came from, or ``none`` for a missing optional one.
        self.sources: dict[str, str] = {}
        for name in CONFIGURABLE:
            self.get(name)

    def get(self, name: str) -> str:
        if name not in self.texts:
            self.texts[name] = self._load(name)
        return self.texts[name]

    def _load(self, name: str) -> str:
        if name in CONFIGURABLE and self.config_dir is not None:
            path = self.config_dir / f"{name}.md"
            if path.is_file():
                try:
                    text = path.read_text(encoding="utf-8").strip()
                except OSError as exc:
                    raise ConfigError(f"cannot read prompt file {path}: {exc}") from exc
                if not text and name not in OPTIONAL:
                    raise ConfigError(f"prompt file {path} is empty")
                self.sources[name] = str(path)
                return text
        if name in OPTIONAL:
            self.sources[name] = "none"
            return ""
        self.sources[name] = str(PACKAGE_DIR / f"{name}.md")
        return packaged(name)
