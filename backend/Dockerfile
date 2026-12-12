# DocuMind AI backend (FastAPI). Build context: ./backend
FROM python:3.13-slim

# Tesseract OCR with Bangla + English language data
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-ben tesseract-ocr-eng \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

WORKDIR /app
COPY requirements.txt .
# CPU-only PyTorch wheels: containers can't use the Apple GPU, and the default
# Linux wheels bundle several GB of NVIDIA libraries.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY alembic.ini .
COPY alembic ./alembic
COPY app ./app

# Run as an unprivileged user
RUN useradd --create-home --uid 1000 documind \
    && mkdir -p /app/storage/uploads /models \
    && chown -R documind:documind /app/storage /models
USER documind

EXPOSE 8000
# Apply database migrations, then start the API.
CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
