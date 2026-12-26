"""Skill loader. A skill is a folder in this package holding a ``SKILL.md``.

``SKILL.md`` starts with a short header — ``name`` (the folder name) and a one-line
``description`` of when to use it — between ``---`` lines. Only that index goes
into the system prompt; the ``read_skill`` tool loads the full text, or another
file in the skill's folder, when the model decides it needs it.

``{{name}}`` placeholders in skill text are filled from ``values``, so a skill can
name things only known at runtime (how to run ``kaltsit`` on this machine).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from kaltsit.utils.errors import ConfigError

PACKAGE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    folder: Path


class SkillLibrary:
    def __init__(self, folder: Path = PACKAGE_DIR, values: Mapping[str, str] | None = None):
        self.folder = folder
        self.values = dict(values or {})
        self.skills = {skill.name: skill for skill in _scan(folder)}

    def index(self) -> list[Skill]:
        return sorted(self.skills.values(), key=lambda skill: skill.name)

    def read(self, name: str, file: str = "SKILL.md") -> str:
        """The text of one file in a skill; always text, errors included."""
        skill = self.skills.get(name)
        if skill is None:
            return f"error: no skill {name!r}; available: {', '.join(self.skills) or 'none'}"
        path = (skill.folder / (file or "SKILL.md")).resolve()
        if not path.is_relative_to(skill.folder) or not path.is_file():
            files = sorted(str(p.relative_to(skill.folder)) for p in skill.folder.rglob("*.md"))
            return f"error: no file {file!r} in skill {name!r}; files: {', '.join(files)}"
        text = path.read_text(encoding="utf-8")
        for key, value in self.values.items():
            text = text.replace("{{" + key + "}}", value)
        return text


def _scan(folder: Path) -> list[Skill]:
    skills = []
    for path in sorted(folder.glob("*/SKILL.md")):
        header = _header(path)
        name, description = header.get("name", ""), header.get("description", "")
        if name != path.parent.name or not description:
            raise ConfigError(
                f"{path} needs a header with name: {path.parent.name} and a description"
            )
        skills.append(Skill(name, description, path.parent.resolve()))
    return skills


def _header(path: Path) -> dict[str, str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    header = {}
    for line in lines[1:]:
        if line.strip() == "---":
            break
        key, _, value = line.partition(":")
        header[key.strip()] = value.strip()
    return header
