"""Turns a transcript into a reply.

Kept deliberately simple here — this repo's focus is the real-time audio
pipeline (VAD, barge-in, streaming STT/TTS), not the agent reasoning
itself (see the separate `fastapi-langgraph-agent` repo for a fuller
LangGraph ReAct agent with tool calling). Model selection: ChatGroq when
GROQ_API_KEY is set (free tier, fast), ChatOpenAI when OPENAI_API_KEY is
set, and otherwise a tiny scripted responder so the full voice loop can be
exercised offline.
"""
from __future__ import annotations

import os

def _scripted_reply(transcript: str) -> str:
    text = transcript.lower()
    if "time" in text:
        return "I don't have a clock wired up in this demo, but I heard you ask about the time."
    if not text.strip():
        return "I didn't catch that, could you repeat it?"
    return f"You said: {transcript}"

def reply_to(transcript: str) -> str:
    # Note: FAKE_MODE (VOICE_AGENT_FAKE_MODE) only governs STT/TTS, which
    # need a real model download and more CPU/RAM than this free-tier
    # instance wants to spend. Text generation is cheap (just a network
    # call), so it uses a real key whenever one is configured, regardless
    # of FAKE_MODE.
    if os.getenv("GROQ_API_KEY"):
        from langchain_groq import ChatGroq

        model = ChatGroq(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.3
        )
        response = model.invoke(
            [
                ("system", "You are a terse voice assistant. Keep replies to one short sentence."),
                ("user", transcript),
            ]
        )
        return response.content

    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0.3)
        response = model.invoke(
            [
                ("system", "You are a terse voice assistant. Keep replies to one short sentence."),
                ("user", transcript),
            ]
        )
        return response.content

    return _scripted_reply(transcript)
