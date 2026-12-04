from app.tts import ToneSynthesizer


def test_synthesize_stream_yields_one_chunk_per_word():
    synth = ToneSynthesizer(seconds_per_word=0.05)
    chunks = list(synth.synthesize_stream("hello there world"))
    assert len(chunks) == 3
    assert all(isinstance(chunk, bytes) and len(chunk) > 0 for chunk in chunks)


def test_synthesize_stream_handles_empty_text():
    synth = ToneSynthesizer(seconds_per_word=0.05)
    chunks = list(synth.synthesize_stream(""))
    assert len(chunks) == 1  # falls back to a single placeholder tone
