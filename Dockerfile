FROM python:3.11-slim

# libsndfile/ffmpeg aren't strictly required for raw PCM16 input, but
# faster-whisper's dependencies (ctranslate2) need libgomp at runtime, and
# webrtcvad needs a C compiler to build its extension during pip install.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    gcc \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
