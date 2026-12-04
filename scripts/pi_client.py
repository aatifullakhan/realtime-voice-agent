"""Embedded (Raspberry Pi) client: streams mic audio to the server over a
WebSocket and plays back the streamed TTS reply, with barge-in.

This is the hardware-facing half of the project — it needs a real mic and
speaker (e.g. a USB audio HAT on a Pi) via `sounddevice`, so it isn't run
as part of the test suite. It's included to show the full mic -> network
-> speaker loop end to end; point `SERVER_URL` at wherever
`app.main:app` (this repo's FastAPI server) is running.

Usage (on the Pi):
    pip install sounddevice websockets
    python scripts/pi_client.py
"""
from __future__ import annotations

import asyncio
import sys

import websockets

SERVER_URL = "ws://localhost:8000/ws/audio"
SAMPLE_RATE = 16_000
CHUNK_SAMPLES = 480  # 30 ms at 16 kHz, matches the server's VAD frame size
SILENCE_TIMEOUT_S = 0.8  # how long a gap triggers "end of utterance"


async def stream_microphone(websocket) -> None:
    """Read mic frames and forward them; send END_OF_UTTERANCE after a
    period of silence (a simple client-side VAD/energy gate would normally
    decide this — omitted here since it duplicates app.vad)."""
    import sounddevice as sd

    loop = asyncio.get_event_loop()
    queue: asyncio.Queue[bytes] = asyncio.Queue()

    def _callback(indata, _frames, _time, _status):
        loop.call_soon_threadsafe(queue.put_nowait, bytes(indata))

    with sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        blocksize=CHUNK_SAMPLES,
        dtype="int16",
        channels=1,
        callback=_callback,
    ):
        while True:
            frame = await queue.get()
            await websocket.send(frame)


async def play_replies(websocket) -> None:
    """Receive streamed TTS audio and play it, printing transcripts as
    they come in. Stops playback immediately on a BARGE_IN message."""
    import sounddevice as sd

    stream = sd.RawOutputStream(samplerate=SAMPLE_RATE, dtype="int16", channels=1)
    stream.start()

    async for message in websocket:
        if isinstance(message, bytes):
            stream.write(message)
        elif message == "BARGE_IN":
            stream.stop()
            stream.start()
        elif message.startswith("TRANSCRIPT:"):
            print(f"[you said] {message.removeprefix('TRANSCRIPT:')}")
        elif message.startswith("REPLY_TEXT:"):
            print(f"[assistant] {message.removeprefix('REPLY_TEXT:')}")


async def main() -> None:
    async with websockets.connect(SERVER_URL) as websocket:
        await asyncio.gather(stream_microphone(websocket), play_replies(websocket))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(0)
