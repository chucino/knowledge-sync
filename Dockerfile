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
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

# Create non-root user (UID/GID 1000) and prepare runtime directories.
# Entrypoint adjusts ownership of runtime-mounted volumes (e.g. Railway /data)
# and drops privileges to appuser via setpriv before executing Python.
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /data/articles \
    && chown -R appuser:appuser /app /data \
    && sed -i 's/\r$//' /usr/local/bin/docker-entrypoint.sh \
    && chmod 755 /usr/local/bin/docker-entrypoint.sh

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh", "python", "main.py"]
CMD []
