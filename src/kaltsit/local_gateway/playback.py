"""Speaker output. The only module that touches ``sounddevice`` for output."""

from __future__ import annotations

import logging

import numpy as np
import sounddevice as sd

from kaltsit.local_gateway.devices import (
    describe_device,
    device_info,
    device_rate,
    resolve_device,
)
from kaltsit.utils.common import resample
from kaltsit.utils.errors import AudioError, ConfigError

log = logging.getLogger(__name__)


class Speaker:
    def __init__(self, output_device: str = "") -> None:
        self.device = resolve_device(output_device)
        info = device_info(self.device)
        if info is not None and str(info.get("name", "")).startswith("alsa_"):
            # sounddevice's playback onto a PulseAudio *plugin* device deadlocks.
            raise ConfigError(
                "AUDIO_OUTPUT_DEVICE points at a PulseAudio device; use the ALSA "
                "hw name instead (e.g. 'hw:1,0') or leave it empty"
            )
        self._rate = device_rate(self.device)
        log.info("output device: %s", describe_device("output", self.device))

    def play(self, audio: np.ndarray, sample_rate: int) -> None:
        """Play a buffer and block until it finishes."""
        rate = self._rate or sample_rate
        try:
            sd.play(resample(audio, sample_rate, rate), samplerate=rate, device=self.device)
            sd.wait()
        except sd.PortAudioError as exc:  # type: ignore[attr-defined]
            raise AudioError(f"playback failed: {exc}") from exc
