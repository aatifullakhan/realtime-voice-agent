"""Shared audio/pipeline configuration."""
from __future__ import annotations

import os

SAMPLE_RATE = 16_000          # Hz — what Whisper and WebRTC VAD both expect
FRAME_MS = 30                  # VAD frame size in milliseconds
FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_MS / 1000)
BYTES_PER_SAMPLE = 2           # 16-bit PCM

WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "base")
VAD_AGGRESSIVENESS = int(os.getenv("VAD_AGGRESSIVENESS", "2"))  # 0-3

# When set, STT/TTS run in a deterministic offline mode instead of loading
# real models — used for unit tests and for demos with no GPU/network.
FAKE_MODE = os.getenv("VOICE_AGENT_FAKE_MODE", "0") == "1"
