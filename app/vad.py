"""Voice-activity detection and barge-in support.

Wraps WebRTC VAD (the same voice-activity detector used in Chrome/WebRTC)
to classify fixed-size PCM16 frames as speech or silence, and tracks
whether the user has started talking over an in-progress TTS playback
("barge-in").
"""
from __future__ import annotations

from dataclasses import dataclass, field

import webrtcvad

from app.config import FRAME_SAMPLES, BYTES_PER_SAMPLE, SAMPLE_RATE, VAD_AGGRESSIVENESS

FRAME_BYTES = FRAME_SAMPLES * BYTES_PER_SAMPLE


class FrameSizeError(ValueError):
    """Raised when a frame isn't exactly one VAD frame's worth of audio."""


@dataclass
class BargeInDetector:
    """Tracks speech/silence across frames and flags barge-in events.

    A barge-in is declared when `min_speech_frames` consecutive speech
    frames are observed while the pipeline is marked as "assistant
    speaking" (i.e. TTS audio is currently being played to the user).
    """

    aggressiveness: int = VAD_AGGRESSIVENESS
    min_speech_frames: int = 3
    _vad: webrtcvad.Vad = field(init=False, repr=False)
    _consecutive_speech: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self._vad = webrtcvad.Vad(self.aggressiveness)

    def is_speech(self, frame: bytes) -> bool:
        if len(frame) != FRAME_BYTES:
            raise FrameSizeError(
                f"expected a {FRAME_BYTES}-byte frame at {SAMPLE_RATE} Hz, got {len(frame)}"
            )
        return self._vad.is_speech(frame, SAMPLE_RATE)

    def process(self, frame: bytes, assistant_speaking: bool) -> bool:
        """Feed one frame in; return True exactly on the frame where a
        barge-in should be triggered."""
        speech = self.is_speech(frame)
        self._consecutive_speech = self._consecutive_speech + 1 if speech else 0

        if assistant_speaking and self._consecutive_speech == self.min_speech_frames:
            return True
        return False

    def reset(self) -> None:
        self._consecutive_speech = 0


def chunk_into_frames(pcm16_audio: bytes) -> list[bytes]:
    """Split a raw PCM16 byte string into fixed-size VAD frames, dropping
    any trailing partial frame."""
    n_frames = len(pcm16_audio) // FRAME_BYTES
    return [
        pcm16_audio[i * FRAME_BYTES : (i + 1) * FRAME_BYTES] for i in range(n_frames)
    ]
