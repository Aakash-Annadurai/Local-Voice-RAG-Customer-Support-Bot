FROM python:3.11-slim

# System dependencies for audio + build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        libsndfile1 \
        portaudio19-dev \
        espeak-ng \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY config.yaml .
COPY download_models.py .
COPY server.py .
COPY src/ src/
COPY static/ static/

# Create directories the pipeline expects
RUN mkdir -p data/raw_docs data/processed index models eval/runs eval/exports

# Expose Flask port
EXPOSE 5000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/')" || exit 1

# Default: launch web server
# Models must be downloaded first (see README)
CMD ["python", "server.py"]
