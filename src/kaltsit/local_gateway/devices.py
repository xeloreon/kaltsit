"""Device selection and description for capture and playback.

``sounddevice`` is imported lazily, so this module (and its tests) stay importable
without PortAudio. Everything here is either pure or a thin query wrapper.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def resolve_device(value: str) -> int | str | None:
    """``""`` -> None (system default), ``"5"`` -> 5, anything else -> that name."""
    text = (value or "").strip()
    if not text:
        return None
    if text.isdigit():
        return int(text)
    return text


def describe_device(
    kind: str,
    device: int | str | None = None,
    *,
    query: Callable[..., dict[str, Any]] | None = None,
    hostapis: Callable[[int], dict[str, Any]] | None = None,
) -> str:
    """Describe the pinned ``device``, or the system default for ``kind``."""
    if query is None or hostapis is None:
        import sounddevice as sd  # noqa: PLC0415 - lazy, keeps the module light

        query, hostapis = sd.query_devices, sd.query_hostapis
    try:
        info = query(kind=kind) if device is None else query(device)
        api = hostapis(info["hostapi"])["name"]
    except Exception as exc:  # device missing, PortAudio absent, ...
        return f"unavailable ({exc})"
    channels = info["max_input_channels" if kind == "input" else "max_output_channels"]
    suffix = " (system default)" if info["name"] == "default" else ""
    return (
        f"{info['name']} [{api}, index {info['index']}, "
        f"{int(info['default_samplerate'])} Hz, {channels} ch]{suffix}"
    )


def device_info(
    device: int | str | None, *, query: Callable[[Any], dict[str, Any]] | None = None
) -> dict[str, Any] | None:
    """Raw ``query_devices`` entry for a pinned device; None for default/missing."""
    if device is None:
        return None
    if query is None:
        import sounddevice as sd  # noqa: PLC0415

        query = sd.query_devices
    try:
        return query(device)
    except Exception:  # unknown device: let the stream open report it
        return None


def device_rate(
    device: int | str | None, *, query: Callable[[Any], dict[str, Any]] | None = None
) -> int | None:
    """The device's own samplerate, or None when we should not override it."""
    info = device_info(device, query=query)
    if info is None:
        return None
    return int(info["default_samplerate"]) or None
