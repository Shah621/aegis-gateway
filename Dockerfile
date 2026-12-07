# syntax=docker/dockerfile:1.7
# aegis-gateway image (also runs the mock upstream: `aegis mock-server`).
#   docker build -t aegis-gateway .
#   docker run -p 8080:8080 -e AEGIS_BOOTSTRAP_API_KEY=ag-dev-... -e AEGIS_CONFIG_PATH=/app/configs/demo.yaml aegis-gateway

ARG PYTHON_VERSION=3.12

FROM ghcr.io/astral-sh/uv:0.13.13 AS uv

FROM python:${PYTHON_VERSION}-slim AS builder
COPY --from=uv /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra semantic
COPY README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --extra semantic

FROM python:${PYTHON_VERSION}-slim AS runtime
LABEL org.opencontainers.image.title="aegis-gateway" \
      org.opencontainers.image.description="Enterprise LLM API gateway" \
      org.opencontainers.image.licenses="MIT"
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/app/.cache/huggingface \
    AEGIS_CONFIG_PATH=/app/configs/gateway.yaml
RUN groupadd --system --gid 10001 aegis \
 && useradd --system --uid 10001 --gid aegis --home-dir /app aegis
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --chown=aegis:aegis configs ./configs
RUN mkdir -p /app/data /app/.cache && chown -R aegis:aegis /app/data /app/.cache
USER aegis
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=2).status != 200)"]
ENTRYPOINT ["aegis"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8080"]
