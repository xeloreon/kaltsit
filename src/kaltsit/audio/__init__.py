"""Audio subsystem.

Submodules are imported explicitly by callers (``kaltsit.audio.vad``,
``kaltsit.audio.capture``, ...); only capture and playback touch sounddevice, so
everything else imports without a sound stack.
"""
