"""Speech-to-text wrapper around faster-whisper.

Loads the model lazily (it's a few hundred MB) and exposes a single
`transcribe` entry point that takes raw PCM16 mono audio at SAMPLE_RATE.
In FAKE_MODE (no model download / no GPU needed) it returns a canned
transcript so the rest of the pipeline can be developed and tested
offline.
"""
from __future__ import annotations

import io
import wave
from functools import lru_cache

import numpy as np

from app.config import FAKE_MODE, SAMPLE_RATE, WHISPER_MODEL_SIZE


@lru_cache(maxsize=1)
def _load_model():
    from faster_whisper import WhisperModel

    # CPU by default so this runs on a Raspberry Pi; set device="cuda" on a
    # GPU host.
    return WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")


def pcm16_bytes_to_float32(pcm16_audio: bytes) -> np.ndarray:
    """Convert raw little-endian PCM16 bytes to a float32 array in [-1, 1],
    the format faster-whisper expects."""
    ints = np.frombuffer(pcm16_audio, dtype=np.int16)
    return ints.astype(np.float32) / 32768.0


def transcribe(pcm16_audio: bytes) -> str:
    """Transcribe a utterance's worth of raw PCM16 mono audio to text."""
    if FAKE_MODE:
        return "(fake transcript: hello assistant)"

    audio = pcm16_bytes_to_float32(pcm16_audio)
    model = _load_model()
    segments, _info = model.transcribe(audio, language="en", beam_size=1)
    return " ".join(segment.text.strip() for segment in segments).strip()


def wav_bytes_to_pcm16(wav_bytes: bytes) -> bytes:
    """Helper for tests/tools: unwrap a mono 16 kHz WAV file to raw PCM16."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
        assert wav_file.getframerate() == SAMPLE_RATE, "expected 16 kHz audio"
        assert wav_file.getnchannels() == 1, "expected mono audio"
        return wav_file.readframes(wav_file.getnframes())
