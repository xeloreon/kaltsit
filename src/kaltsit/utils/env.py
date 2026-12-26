"""Environment helpers (stdlib only)."""

from __future__ import annotations

import os


def clean_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for system programs run from inside the frozen ``.deb`` binary.

    PyInstaller puts its unpacked ``_MEI`` folder first in ``LD_LIBRARY_PATH``, and
    the bundled libraries there (an older libstdc++) break system binaries such as
    ``apt``. Restore the pre-bundle value the bootloader saved, or drop the bundle.
    """
    result = dict(os.environ if env is None else env)
    original = result.pop("LD_LIBRARY_PATH_ORIG", None)
    if original is not None:
        result["LD_LIBRARY_PATH"] = original
        return result
    kept = [e for e in result.get("LD_LIBRARY_PATH", "").split(":") if e and "_MEI" not in e]
    if kept:
        result["LD_LIBRARY_PATH"] = ":".join(kept)
    else:
        result.pop("LD_LIBRARY_PATH", None)
    return result
