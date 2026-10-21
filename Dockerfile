FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_PATH=/app/models/current/detector.joblib \
    MODELS_DIR=/app/models \
    THRESHOLD_PATH=/app/models/current/threshold.json \
    GOOD_RECORDS_DIR=/data/records/good \
    BAD_RECORDS_DIR=/data/records/bad

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libsndfile1 \
        libopencore-amrnb0 \
        libopencore-amrwb0 \
        libopus0 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

COPY .env.example ./
COPY models ./models
COPY scripts ./scripts

RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /data/records/good /data/records/bad /app/models \
    && chown -R appuser:appuser /app /data
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')" || exit 1

CMD ["uvicorn", "bad_audio.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
