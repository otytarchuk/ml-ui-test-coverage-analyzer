FROM python:3.12-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    TCA_ARTIFACTS_DIR=/artifacts FASTEMBED_CACHE_PATH=/models
# libgomp1: OpenMP runtime for LightGBM (the element ranker).
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev

# API: no browser needed.
FROM base AS api
EXPOSE 8000
CMD ["uvicorn", "tca.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

# Worker: executes runs, needs Chromium and its system libraries.
FROM base AS worker
ENV PLAYWRIGHT_BROWSERS_PATH=/ms-playwright
# libatomic1: needed by Playwright's bundled Node driver on slim images.
RUN apt-get update && apt-get install -y --no-install-recommends libatomic1 \
    && playwright install --with-deps chromium \
    && rm -rf /var/lib/apt/lists/*
CMD ["arq", "tca.worker.WorkerSettings"]
