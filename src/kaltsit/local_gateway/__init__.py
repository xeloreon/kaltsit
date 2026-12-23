"""Local gateway: ``/call`` on this machine's mic and speakers.

``pipeline`` is the call loop (mic -> STT -> agent -> TTS -> speakers). The Discord
gateway has its own hearing and playback; this package is only the local side. Submodules are imported explicitly (``...local_gateway.vad``,
``...local_gateway.capture``); only capture and playback touch sounddevice, so the
rest imports without a sound stack.
"""
