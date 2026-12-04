"""Text-to-speech wrapper.

Real TTS engines (cloud APIs or on-device models) vary a lot in setup
requirements, so this module defines a small `Synthesizer` protocol plus a
deterministic offline implementation (a sine-wave "tone" per word) that
lets the rest of the streaming pipeline — chunking, barge-in, playback —
be built and tested without any external TTS dependency. Swap
`get_synthesizer()` for a real engine (e.g. a cloud TTS SDK) in production.
"""
from __future__ import annotations

from typing import Iterator, Protocol

import numpy as np

from app.config import SAMPLE_RATE


class Synthesizer(Protocol):
    def synthesize_stream(self, text: str) -> Iterator[bytes]:
        """Yield PCM16 audio chunks for the given text, in playback order."""
        ...


class ToneSynthesizer:
    """Deterministic offline stand-in for a real TTS engine.

    Emits one short sine-wave "blip" per word so the pipeline has real
    audio bytes to stream and play, without requiring a TTS model or
    network access. This is what runs under FAKE_MODE / in tests.
    """

    def __init__(self, seconds_per_word: float = 0.2, frequency_hz: float = 440.0):
        self.seconds_per_word = seconds_per_word
        self.frequency_hz = frequency_hz

    def _tone(self, duration_s: float) -> bytes:
        t = np.linspace(0, duration_s, int(SAMPLE_RATE * duration_s), endpoint=False)
        wave = 0.2 * np.sin(2 * np.pi * self.frequency_hz * t)
        return (wave * 32767).astype(np.int16).tobytes()

    def synthesize_stream(self, text: str) -> Iterator[bytes]:
        words = text.split() or ["..."]
        for _word in words:
            yield self._tone(self.seconds_per_word)


def get_synthesizer() -> Synthesizer:
    return ToneSynthesizer()
