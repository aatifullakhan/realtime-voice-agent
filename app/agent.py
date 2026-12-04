"""Turns a transcript into a reply.

Kept deliberately simple here — this repo's focus is the real-time audio
pipeline (VAD, barge-in, streaming STT/TTS), not the agent reasoning
itself (see the separate `fastapi-langgraph-agent` repo for a fuller
LangGraph ReAct agent with tool calling). In FAKE_MODE, or with no
OPENAI_API_KEY, this falls back to a tiny scripted responder so the full
voice loop can be exercised offline.
"""
from __future__ import annotations

import os

from app.config import FAKE_MODE


def _scripted_reply(transcript: str) -> str:
    text = transcript.lower()
    if "time" in text:
        return "I don't have a clock wired up in this demo, but I heard you ask about the time."
    if not text.strip():
        return "I didn't catch that, could you repeat it?"
    return f"You said: {transcript}"


def reply_to(transcript: str) -> str:
    if FAKE_MODE or not os.getenv("OPENAI_API_KEY"):
        return _scripted_reply(transcript)

    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0.3)
    response = model.invoke(
        [
            ("system", "You are a terse voice assistant. Keep replies to one short sentence."),
            ("user", transcript),
        ]
    )
    return response.content
