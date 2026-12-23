FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ARTICLES_DIR=/data/articles \
    STATE_PATH=/data/upload_manifest.json

WORKDIR /app

# Install production dependencies first to leverage Docker layer caching.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy only production source code (secrets/state/tests excluded via .dockerignore).
COPY src/ ./src/
COPY main.py ask.py ./

# Create non-root user and writable persistent data directory.
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /data/articles \
    && chown -R appuser:appuser /app /data

USER appuser

ENTRYPOINT ["python", "main.py"]
CMD []
