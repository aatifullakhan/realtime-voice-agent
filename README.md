# Real-Time Voice Agent (Embedded Hardware)

A full-duplex voice pipeline — **mic → STT → agent → TTS → speaker** —
built for low-latency, barge-in-capable conversations on embedded hardware
(e.g. a Raspberry Pi), with the heavy inference running server-side.

## Architecture

```
 Raspberry Pi (scripts/pi_client.py)        Server (app/main.py)
 ┌──────────────────────────┐   PCM16 WS   ┌───────────────────────────┐
 │ mic  --streaming-->      │ ───────────> │ VAD (barge-in detection)  │
 │                          │              │ faster-whisper STT        │
 │ speaker <--streaming--   │ <─────────── │ agent reply generation    │
 └──────────────────────────┘              │ streaming TTS synthesis   │
                                            └───────────────────────────┘
```

- **`app/vad.py`** — WebRTC VAD wrapped in a `BargeInDetector`: watches
  incoming mic frames while the assistant is talking and flags a
  **barge-in** the moment the user starts speaking over it, so playback
  can be cut short.
- **`app/stt.py`** — [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
  wrapper (CPU/int8 by default, so it runs on a Pi). Supports a fake
  offline mode for tests/CI.
- **`app/tts.py`** — a pluggable `Synthesizer` interface; ships with a
  deterministic offline `ToneSynthesizer` so the streaming/playback and
  barge-in logic can be fully tested without a real TTS engine. Swap in a
  real engine for production.
- **`app/pipeline.py`** — `VoicePipeline`, the transport-agnostic state
  machine tying VAD → STT → agent → TTS together for one session.
- **`app/main.py`** — FastAPI WebSocket server (`/ws/audio`) implementing
  the streaming protocol described in its docstring.
- **`scripts/pi_client.py`** — the hardware-facing client: reads the Pi's
  mic via `sounddevice`, streams it to the server, and plays back the
  streamed reply — stopping immediately on a barge-in.

## Running the server

```bash
pip install -r requirements.txt
export VOICE_AGENT_FAKE_MODE=1   # skip loading the real Whisper model
uvicorn app.main:app --reload
```

Unset `VOICE_AGENT_FAKE_MODE` (and optionally set `WHISPER_MODEL_SIZE`,
default `base`) to use real speech-to-text.

## Running with Docker

```bash
docker build -t realtime-voice-agent .
docker run -p 8000:8000 -e VOICE_AGENT_FAKE_MODE=1 realtime-voice-agent
```

## Running the Pi client

On the device with a mic/speaker attached:

```bash
pip install sounddevice websockets
python scripts/pi_client.py
```

## Tests

```bash
pytest
```

All tests run fully offline (VAD is exercised with a mocked detector, STT/
TTS run in fake mode) — no microphone, speaker, or model download needed.

## Status

In progress — this repo currently covers the full streaming/barge-in
pipeline end to end in fake/offline mode; swapping in the real Whisper
model and a production TTS engine is the next step before deploying to a
physical Pi.
