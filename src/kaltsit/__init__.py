"""Kaltsit — a voice AI agent with an Arknights-inspired persona."""

from importlib.metadata import version

# pyproject.toml is the only place the version is written; this reads the
# installed package metadata (the binary carries it via --copy-metadata).
__version__ = version("kaltsit-ai-agent")

__all__ = ["__version__"]
