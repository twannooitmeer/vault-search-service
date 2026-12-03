# syntax=docker/dockerfile:1.7
# vault-search: search an Obsidian vault by words and by meaning. See README.md.
# onnxruntime and a tokenizer, no torch: the image stays small and the model
# runs on the CPU. git for the read-only vault checkout.

FROM python:3.12-slim

# ORT_DISABLE_TELEMETRY: onnxruntime otherwise contacts Microsoft's telemetry
# endpoint from inside the container (vault_search/embedder.py has the detail).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ORT_DISABLE_TELEMETRY=1

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 1000 app && useradd --uid 1000 --gid 1000 --shell /usr/sbin/nologin --create-home app

WORKDIR /app

# From uv.lock, not pyproject's ranges: a lock bump is a rebuilt image.
COPY --from=ghcr.io/astral-sh/uv:0.11.16 /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
RUN UV_PROJECT_ENVIRONMENT=/usr/local UV_PYTHON_DOWNLOADS=never \
    uv sync --frozen --no-dev --no-install-project --inexact --no-cache

# The lexical half: the plugin's bin/vault-search at the commit pinned in
# vault_search/tool.lock, checked by SHA-256 here and again at start.
COPY vault_search/tool.lock ./vault_search/tool.lock
COPY scripts/fetch_tool.py ./scripts/fetch_tool.py
RUN python scripts/fetch_tool.py /app/tool/vault-search

COPY sql/ ./sql/
COPY vault_search/ ./vault_search/

# The checkout and the model live on volumes; created here so the non-root
# user owns the mount points.
RUN mkdir -p /vault /models && chown 1000:1000 /vault /models

USER app

EXPOSE 8000

CMD ["uvicorn", "vault_search.app:app", "--host", "0.0.0.0", "--port", "8000"]
