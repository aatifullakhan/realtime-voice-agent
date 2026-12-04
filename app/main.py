"""FastAPI server exposing the voice pipeline over a streaming WebSocket.

Protocol on `/ws/audio`:
  - Client sends binary WebSocket frames of raw PCM16 mono audio
    (SAMPLE_RATE from app.config) as it's captured from the mic.
  - Client sends the text message "END_OF_UTTERANCE" when it detects (or
    the user indicates) the end of their turn.
  - Server replies with binary PCM16 audio chunks for the assistant's
    speech, followed by a text message "END_OF_REPLY". If the client sends
    more audio while the server is still streaming a reply and barge-in
    fires, the server stops sending audio for that turn early.

A Raspberry Pi client would open this same WebSocket and stream real mic
audio in real-time instead of a pre-recorded file.
"""
from __future__ import annotations

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from app.pipeline import VoicePipeline

app = FastAPI(
    title="Real-Time Voice Agent",
    description="Streaming mic -> STT -> agent -> TTS -> speaker voice pipeline.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.websocket("/ws/audio")
async def audio_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    pipeline = VoicePipeline()

    try:
        while True:
            message = await websocket.receive()

            # The low-level `receive()` surfaces the disconnect as a plain
            # message rather than raising WebSocketDisconnect itself, so we
            # have to check for it explicitly instead of only relying on
            # the except clause below.
            if message.get("type") == "websocket.disconnect":
                return

            if message.get("bytes") is not None:
                interrupted = pipeline.handle_incoming_audio(message["bytes"])
                if interrupted:
                    await websocket.send_text("BARGE_IN")

            elif message.get("text") == "END_OF_UTTERANCE":
                result = pipeline.end_of_utterance()
                await websocket.send_text(f"TRANSCRIPT:{result.transcript}")
                await websocket.send_text(f"REPLY_TEXT:{result.reply_text}")
                for chunk in result.audio_chunks:
                    await websocket.send_bytes(chunk)
                await websocket.send_text("END_OF_REPLY")

    except WebSocketDisconnect:
        return
