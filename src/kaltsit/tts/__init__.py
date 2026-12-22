"""Text-to-speech subsystem: the engine registry.

Any adapter with ``stream(text) -> Iterable[(audio, sample_rate)]`` can be
registered here and named in ``TTS_ENGINES`` (``kaltsit.config``).
``kaltsit.tts.stream`` has sentence splitting and the producer pipeline an
adapter can reuse.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from kaltsit.config import TTS_ENGINES, Config, TtsConfig
from kaltsit.tts.elevenlabs import ElevenLabsTTS
from kaltsit.utils.errors import ConfigError

ENGINES: dict[str, Callable[[TtsConfig], Any]] = {
    "elevenlabs": ElevenLabsTTS,
}

assert tuple(ENGINES) == TTS_ENGINES, "engine registry and config disagree"


def build_tts(config: Config, engine: str | None = None) -> Any:
    """Instantiate the configured TTS engine, failing loudly when none exists."""
    if not ENGINES:
        raise ConfigError(
            "no tts engine registered: add an adapter to kaltsit.tts.ENGINES "
            "and its name to TTS_ENGINES in config.py"
        )
    name = (engine or config.tts.engine).strip().lower()
    if name not in ENGINES:
        raise ConfigError(f"unknown tts engine {name!r}; choose from {sorted(ENGINES)}")
    return ENGINES[name](config.tts)
