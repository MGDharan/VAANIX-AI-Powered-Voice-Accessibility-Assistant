# JARVIS Web Command Center — Docker Image
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=3000 \
    HOST=0.0.0.0

WORKDIR /app

# Install minimal system dependencies for psutil/networking
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt ./
RUN pip install --upgrade pip && pip install -r requirements-docker.txt

# Copy application code
COPY . .

# Ensure runtime directories exist
RUN mkdir -p /app/config /app/memory /app/uploads /app/snapshots

EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:3000/api/health || exit 1

CMD ["python", "web_app.py"]

