"""Small helpers shared by more than one package."""

from __future__ import annotations

import numpy as np


def resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Linear resample; identity when rates match.

    shortcut: linear interpolation, no anti-alias filter. Fine for speech at
    44.1/48 kHz <-> 16 kHz; revisit if audio quality matters more than CPU.
    """
    if src_rate == dst_rate or audio.size == 0:
        return audio
    out = int(round(audio.size * dst_rate / src_rate))
    if out <= 0:
        return audio[:0]
    src_t = np.arange(audio.size, dtype=np.float64) / src_rate
    dst_t = np.arange(out, dtype=np.float64) / dst_rate
    return np.interp(dst_t, src_t, audio).astype(np.float32)
