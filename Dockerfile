# Stage 1: build the Angular web interface.
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# Stage 2: Python API, which also serves the built web interface.
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 STATIC_DIR=/app/static \
    FASTEMBED_CACHE_PATH=/app/models

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
# Bake the embedding model into the image: no download at start-up.
ARG EMBEDDING_MODEL=Xenova/multilingual-e5-small
RUN python -c "from rugby_rag.embeddings import get_embedder; get_embedder('${EMBEDDING_MODEL}')"
COPY --from=web /web/dist/web/browser ./static

RUN useradd --create-home app && mkdir -p /app/data && chown -R app /app/data /app/models
USER app

# On first start against an empty database, download the law book and index
# it (about a minute); afterwards this is a no-op. Render sets $PORT.
EXPOSE 8000
CMD ["sh", "-c", "rugby-rag ingest --if-missing; uvicorn rugby_rag.api:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
