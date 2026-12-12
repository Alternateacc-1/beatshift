# Serving image: core + serve dependencies only (no torch, lightgbm, mlflow or pyarrow).
# Build from the repo root: docker build -f docker/Dockerfile -t ecg-api .

FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-default-groups --group serve --no-install-project
COPY src ./src
# The project is installed in editable mode, so ecg.config finds configs/ and models/
# next to src/ in /app, as in the repo.
RUN uv sync --frozen --no-default-groups --group serve

FROM python:3.12-slim
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY src ./src
COPY configs ./configs
COPY models/ecg_cnn_causal_v1 ./models/ecg_cnn_causal_v1
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/matplotlib
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"]
# The app writes its own JSON line per request, so uvicorn's access log is off. A worst-case
# strip takes over a minute of CPU, so at most 4 requests are handled at once (503 beyond).
CMD ["uvicorn", "ecg.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log", "--limit-concurrency", "4"]
