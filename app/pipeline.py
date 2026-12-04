"""Orchestrates one turn of the voice loop: VAD -> STT -> agent -> TTS,
with barge-in support.

This is transport-agnostic: `VoicePipeline` just consumes PCM16 frames and
yields events / audio chunks. `app/main.py` wires it to a WebSocket; a
Raspberry Pi client (not included here, since it needs real mic/speaker
hardware) would wire the same class to `sounddevice` or `pyaudio` and a
WebRTC transport for the mic/speaker I/O.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Iterator

from app.agent import reply_to
from app.stt import transcribe
from app.tts import get_synthesizer
from app.vad import BargeInDetector, chunk_into_frames


class PipelineState(Enum):
    LISTENING = auto()
    SPEAKING = auto()  # assistant's TTS audio is being streamed to the client


@dataclass
class TurnResult:
    transcript: str
    reply_text: str
    audio_chunks: list[bytes]
    interrupted: bool = False


@dataclass
class VoicePipeline:
    """One conversation's worth of pipeline state.

    Create one instance per connected client/session.
    """

    state: PipelineState = PipelineState.LISTENING
    _barge_in: BargeInDetector = field(default_factory=BargeInDetector)
    _utterance_buffer: bytearray = field(default_factory=bytearray)

    def handle_incoming_audio(self, pcm16_chunk: bytes) -> bool:
        """Feed microphone audio in. Buffers it for the next STT pass and
        returns True if this chunk should trigger a barge-in (i.e. the
        assistant was speaking and the user just started talking)."""
        self._utterance_buffer.extend(pcm16_chunk)

        interrupted = False
        for frame in chunk_into_frames(pcm16_chunk):
            if self._barge_in.process(frame, assistant_speaking=self.state is PipelineState.SPEAKING):
                interrupted = True

        if interrupted:
            self.state = PipelineState.LISTENING
            self._barge_in.reset()

        return interrupted

    def end_of_utterance(self) -> TurnResult:
        """Call once silence/end-of-turn is detected (or the client signals
        it explicitly). Runs STT -> agent -> TTS for the buffered audio and
        resets the buffer for the next turn."""
        pcm16_audio = bytes(self._utterance_buffer)
        self._utterance_buffer.clear()

        transcript = transcribe(pcm16_audio)
        reply_text = reply_to(transcript)

        self.state = PipelineState.SPEAKING
        synthesizer = get_synthesizer()
        audio_chunks = list(synthesizer.synthesize_stream(reply_text))
        self.state = PipelineState.LISTENING

        return TurnResult(transcript=transcript, reply_text=reply_text, audio_chunks=audio_chunks)

    def stream_reply(self, text: str) -> Iterator[bytes]:
        """Lower-level helper used by the WebSocket handler to stream TTS
        audio chunk by chunk, checking after each chunk whether a barge-in
        has flipped the state back to LISTENING so playback can stop early."""
        self.state = PipelineState.SPEAKING
        synthesizer = get_synthesizer()
        for chunk in synthesizer.synthesize_stream(text):
            if self.state is not PipelineState.SPEAKING:
                return  # barge-in happened mid-utterance; stop playback
            yield chunk
        self.state = PipelineState.LISTENING
