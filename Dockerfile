# Stage 1: Build React + Vite production bundle
FROM node:20-alpine AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
ARG VITE_API_BASE_URL=""
ENV VITE_API_BASE_URL=${VITE_API_BASE_URL}
RUN npm run build

# Stage 2: Python FastAPI + CPU-only PyTorch / Sentence-BERT runtime
FROM python:3.11-slim AS runtime
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.hf_cache \
    SERVE_FRONTEND=true \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-deploy.txt ./
RUN pip install --no-cache-dir -r requirements-deploy.txt

# Pre-cache Sentence-BERT model so cold starts / restarts after sleep are fast
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY ai_module/ ./ai_module/
COPY ida_module/ ./ida_module/
COPY backend/ ./backend/
COPY data/ ./data/
COPY outputs/ ./outputs/
COPY docs/PROJECT_DOCUMENTATION.md ./docs/PROJECT_DOCUMENTATION.md
COPY README.md ./
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Non-root user required by Hugging Face Spaces security guidelines
RUN useradd -m -u 1000 user && chown -R user:user /app
USER user

EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
