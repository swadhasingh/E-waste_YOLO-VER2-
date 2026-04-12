# ── E-Waste Urban Miner — Optimised Dockerfile ───────────────────────────────
# Targets: Hugging Face Spaces Docker, Railway, Render
# Key savings vs naive image:
#   • CPU-only torch (saves ~2.5 GB vs CUDA build)
#   • opencv-python-headless (saves ~200 MB vs full opencv)
#   • --no-cache-dir throughout
#   • Single RUN layer for pip (avoids layer bloat)
#   • .dockerignore excludes weights, venv, __pycache__, node_modules
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

# System deps — libGL for OpenCV headless, libglib for ultralytics
# Note: libgl1-mesa-glx was renamed to libgl1 in Debian Trixie (python:3.11-slim base)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    curl \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Install Python dependencies ───────────────────────────────────────────────
# CRITICAL: torch CPU-only is ~800 MB vs ~2.5 GB for CUDA.
# Your inference runs on CPU anyway (no GPU on free hosting).
COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip

# Step 1 — Install CPU-only PyTorch first, isolated.
# No version pins — let pip pick the latest compatible CPU builds.
# The --index-url ensures ONLY CPU wheels are considered (no CUDA variants).
RUN pip install --no-cache-dir \
        torch torchvision \
        --index-url https://download.pytorch.org/whl/cpu

# Step 2 — Install all other dependencies
RUN pip install --no-cache-dir \
        fastapi \
        uvicorn[standard] \
        python-multipart \
        ultralytics \
        opencv-python-headless \
        pillow \
        python-dotenv \
        langchain-groq \
        langchain-community \
        langchain-core \
        httpx \
        slowapi \
        pydantic \
        chromadb \
        sentence-transformers

# ── Copy application code ─────────────────────────────────────────────────────
# .dockerignore must exclude: venv/, __pycache__/, *.pyc, .git/
# Model weights (best.pt, condition_model_final.pth) are INCLUDED here.
# If they are large, consider downloading them at runtime instead — see below.
COPY . .

# ── Create required directories ───────────────────────────────────────────────
RUN mkdir -p logs rag_db static

# ── Hugging Face Spaces: runs as non-root user 1000 ──────────────────────────
# Required for HF Spaces — harmless on other platforms
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# ── Port ─────────────────────────────────────────────────────────────────────
# Railway/Render: $PORT injected automatically.
# HF Spaces: set PORT=7860 in Space variables. Local: defaults to 8000.
# The CMD below handles both automatically.
EXPOSE 7860
EXPOSE 8000

# ── Start ────────────────────────────────────────────────────────────────────
# Uses $PORT if set (Render/Railway), otherwise falls back to 7860 (HF Spaces)
CMD uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}