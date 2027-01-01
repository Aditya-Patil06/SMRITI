# syntax=docker/dockerfile:1

# ==============================================================================
# Stage 1: Builder — installs core + PostgreSQL/pgvector + CPU-only embeddings
# Zero CUDA, NVIDIA, Triton, dev, or MCP dependencies are installed.
# ==============================================================================
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install pinned CPU-only PyTorch first from the official PyTorch CPU index.
# This prevents pip from resolving CUDA/NVIDIA/Triton wheels from PyPI.
COPY constraints.txt ./
RUN tr -d '\r' < constraints.txt > /tmp/constraints-lf.txt \
    && TORCH_VER="$(grep -E '^torch==' /tmp/constraints-lf.txt | head -n1 | cut -d'=' -f3)" \
    && test -n "$TORCH_VER" \
    && pip install --no-cache-dir --only-binary :all: \
       --index-url https://download.pytorch.org/whl/cpu \
       "torch==${TORCH_VER}+cpu"

# Derive an ephemeral CPU-only constraints file without modifying repo constraints.txt.
RUN grep -viE '^(cuda-|nvidia-|triton==)' /tmp/constraints-lf.txt \
    | sed -E 's/^torch==([0-9][^ ;]*)$/torch==\1+cpu/' \
    > /tmp/constraints-cpu.txt

COPY pyproject.toml README.md ./
COPY smriti/ ./smriti/

# Install only runtime + phase3 (pgvector, psycopg[binary], sentence-transformers).
# Excludes [dev] (pytest*) and [phase4] (mcp) packages.
RUN pip install --no-cache-dir \
    --only-binary :all: --no-binary project-smriti \
    -c /tmp/constraints-cpu.txt \
    ".[phase3]"

# Build-time invariant: guarantee zero GPU/CUDA/Triton packages entered the venv.
RUN python - <<'PY'
import importlib.metadata as md
import torch

forbidden = sorted(
    dist.metadata["Name"]
    for dist in md.distributions()
    if dist.metadata["Name"].lower().startswith(("cuda-", "nvidia-", "triton"))
)
assert not forbidden, f"Forbidden GPU/CUDA packages found in image: {forbidden}"
assert torch.version.cuda is None, f"Expected CPU-only torch, got CUDA={torch.version.cuda}"
print(f"CPU_ONLY_VERIFIED: torch={torch.__version__}")
PY

# ==============================================================================
# Stage 2: Minimal non-root runtime serving ONLY smriti.actions_app:app
# ==============================================================================
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    HOME="/home/smriti" \
    HF_HOME="/home/smriti/.cache/huggingface" \
    SMRITI_ENV="production" \
    SMRITI_DEBUG="false" \
    SMRITI_STORAGE_DIR="/app/storage" \
    SMRITI_EMBEDDING_PROVIDER="local" \
    SMRITI_EMBEDDING_MODEL="all-MiniLM-L6-v2"

# Dedicated unprivileged system user (no shell, fixed UID/GID)
RUN groupadd --gid 10001 smriti \
    && useradd --uid 10001 --gid 10001 --home-dir /home/smriti --create-home --shell /usr/sbin/nologin smriti \
    && mkdir -p /app/storage /home/smriti/.cache/huggingface \
    && chown -R smriti:smriti /app /home/smriti

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
# Include Alembic configuration so operators can run explicit migrations separately.
# Migrations are NEVER executed automatically on container startup.
COPY --chown=smriti:smriti alembic.ini ./
COPY --chown=smriti:smriti alembic/ ./alembic/

USER smriti

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/health/live', timeout=3)"

# Launch ONLY the dedicated read-only authenticated Actions API.
# Never expose smriti.api:app through Docker.
CMD ["uvicorn", "smriti.actions_app:app", "--host", "0.0.0.0", "--port", "8001"]
