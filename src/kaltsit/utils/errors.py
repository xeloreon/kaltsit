"""Exception hierarchy. Everything raised by Kaltsit derives from KaltsitError."""


class KaltsitError(Exception):
    """Base class for all Kaltsit errors."""


class ConfigError(KaltsitError):
    """Invalid or missing configuration (env vars, manifests, paths)."""


class ProviderError(KaltsitError):
    """An LLM/speech provider failed or returned something unusable."""


class AudioError(KaltsitError):
    """Microphone or speaker failure."""


class TranscriptionError(KaltsitError):
    """Speech-to-text failure."""


class SynthesisError(KaltsitError):
    """Text-to-speech failure."""
