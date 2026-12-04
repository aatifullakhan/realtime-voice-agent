from unittest.mock import patch

import pytest

from app.config import FRAME_SAMPLES, BYTES_PER_SAMPLE
from app.vad import BargeInDetector, FrameSizeError, chunk_into_frames

FRAME_BYTES = FRAME_SAMPLES * BYTES_PER_SAMPLE


def silent_frame() -> bytes:
    return b"\x00" * FRAME_BYTES


def test_chunk_into_frames_drops_trailing_partial_frame():
    audio = b"\x00" * (FRAME_BYTES * 3 + 5)
    frames = chunk_into_frames(audio)
    assert len(frames) == 3
    assert all(len(f) == FRAME_BYTES for f in frames)


def test_is_speech_rejects_wrong_frame_size():
    detector = BargeInDetector()
    with pytest.raises(FrameSizeError):
        detector.is_speech(b"\x00" * 10)


def test_barge_in_fires_after_min_consecutive_speech_frames_while_assistant_speaking():
    detector = BargeInDetector(min_speech_frames=3)
    with patch.object(detector._vad, "is_speech", return_value=True):
        results = [detector.process(silent_frame(), assistant_speaking=True) for _ in range(3)]
    assert results == [False, False, True]


def test_no_barge_in_when_assistant_is_not_speaking():
    detector = BargeInDetector(min_speech_frames=3)
    with patch.object(detector._vad, "is_speech", return_value=True):
        results = [detector.process(silent_frame(), assistant_speaking=False) for _ in range(5)]
    assert all(result is False for result in results)


def test_reset_clears_consecutive_speech_count():
    detector = BargeInDetector(min_speech_frames=2)
    with patch.object(detector._vad, "is_speech", return_value=True):
        detector.process(silent_frame(), assistant_speaking=True)
        detector.reset()
        result = detector.process(silent_frame(), assistant_speaking=True)
    assert result is False  # count restarted at 1, not yet at threshold
