FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    LLM_PROVIDER=auto \
    STT_BACKEND=auto \
    ALLOW_DEMO_FALLBACK=true

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt

COPY . .

RUN mkdir -p /app/audio_cache /app/data && \
    chmod -R 777 /app/audio_cache /app/data /app/knowledge_base /app/tools/mandi/data

EXPOSE 7860

CMD ["sh", "-c", "uvicorn api.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
