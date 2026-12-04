import os

os.environ["VOICE_AGENT_FAKE_MODE"] = "1"

from app.config import FRAME_SAMPLES, BYTES_PER_SAMPLE  # noqa: E402
from app.pipeline import PipelineState, VoicePipeline  # noqa: E402

FRAME_BYTES = FRAME_SAMPLES * BYTES_PER_SAMPLE


def test_end_of_utterance_runs_stt_agent_tts_in_fake_mode():
    pipeline = VoicePipeline()
    pipeline.handle_incoming_audio(b"\x00" * FRAME_BYTES * 5)

    result = pipeline.end_of_utterance()

    assert result.transcript  # fake STT still returns a non-empty string
    assert result.reply_text
    assert len(result.audio_chunks) > 0
    assert pipeline.state is PipelineState.LISTENING


def test_utterance_buffer_is_cleared_after_end_of_utterance():
    pipeline = VoicePipeline()
    pipeline.handle_incoming_audio(b"\x01" * FRAME_BYTES)
    pipeline.end_of_utterance()
    assert len(pipeline._utterance_buffer) == 0
