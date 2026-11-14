# syntax=docker/dockerfile:1
# The API server with the model libraries (CPU PyTorch). Weights are not in the image: mount them at /weights.

FROM python:3.13-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
# ffmpeg writes the annotated videos; libgl1 and libglib2.0-0 are what OpenCV links against.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

FROM base AS build
COPY --from=ghcr.io/astral-sh/uv:0.7.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Dependencies first: this layer is rebuilt only when the lock file changes.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra inference --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra inference --no-editable

FROM base
RUN useradd --system --create-home --uid 10001 pv \
    && mkdir -p /weights /work \
    && chown pv:pv /work
COPY --from=build /app/.venv /app/.venv
ENV PATH=/app/.venv/bin:$PATH \
    PV_WEIGHTS_DIR=/weights \
    PV_WORK_DIR=/work \
    PV_DEVICE=cpu \
    YOLO_CONFIG_DIR=/tmp/ultralytics
USER pv
WORKDIR /work
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"]
CMD ["uvicorn", "pvinspect.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
