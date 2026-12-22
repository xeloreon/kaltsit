"""Speech-to-text subsystem: the engine registry.

`elevenlabs` ships as the default engine (Scribe over the official SDK). Anything
with ``transcribe(audio, sampling_rate=16000) -> str`` can be registered in
``ENGINES`` and named in ``STT_ENGINES`` (``kaltsit.config``).

Adapters receive the whole ``SttConfig`` (``config.stt``), so an API-backed engine
reads its credential from the engine-agnostic ``STT_API_KEY`` via
``config.require_api_key()`` instead of inventing a key per vendor.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from kaltsit.config import STT_ENGINES, Config, SttConfig
from kaltsit.stt.elevenlabs import ElevenLabsStt
from kaltsit.utils.errors import ConfigError

ENGINES: dict[str, Callable[[SttConfig], Any]] = {
    "elevenlabs": ElevenLabsStt,
}

assert tuple(ENGINES) == STT_ENGINES, "engine registry and config disagree"


def require_api_key(config: SttConfig) -> str:
    """Return ``STT_API_KEY``, or fail naming it. For API-backed engines only."""
    return config.require_api_key()


def build_stt(config: Config, engine: str | None = None) -> Any:
    """Instantiate the configured STT engine, failing loudly on unknown names."""
    name = (engine or config.stt.engine).strip().lower()
    if name not in ENGINES:
        raise ConfigError(f"unknown stt engine {name!r}; choose from {sorted(ENGINES)}")
    return ENGINES[name](config.stt)
