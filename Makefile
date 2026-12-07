SHELL := /bin/bash
.DEFAULT_GOAL := help

RUN := uv run --no-sync
PORT ?= 8080
CONFIG ?= configs/demo.yaml
DEV_KEY ?= ag-dev-local00000000000000000000000000000000000
ADMIN_KEY ?= admin-local-token

.PHONY: help
help: ## Show this help
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

# ----------------------------------------------------------------------------------------------- setup
.PHONY: setup
setup: ## Create the environment (dev tools + local semantic-cache embeddings)
	uv sync --frozen --extra semantic
	$(RUN) pre-commit install || true

# ----------------------------------------------------------------------------------------------- quality
.PHONY: lint
lint: ## ruff + mypy + lockfile check
	$(RUN) ruff check src tests
	$(RUN) ruff format --check src tests
	$(RUN) mypy
	uv lock --check

.PHONY: format
format: ## Auto-format
	$(RUN) ruff format src tests
	$(RUN) ruff check --fix src tests

.PHONY: test
test: ## Unit + in-process end-to-end tests (no services needed, ~10 s)
	$(RUN) pytest -q

.PHONY: test-integration
test-integration: ## Tests against real Redis 8 + PostgreSQL (`make up-deps` first)
	AEGIS_TEST_REDIS_URL=redis://localhost:6379/15 \
	AEGIS_TEST_DATABASE_URL=postgresql+asyncpg://aegis:aegis@localhost:5432/aegis \
	$(RUN) pytest -q -m integration

.PHONY: cov
cov: ## Tests with coverage
	$(RUN) pytest -q --cov=aegis --cov-report=term-missing

.PHONY: smoke
smoke: ## Real processes over real HTTP: mock upstream + gateway + requests (~10 s)
	bash scripts/smoke.sh

# ----------------------------------------------------------------------------------------------- run
.PHONY: dev
dev: ## Run the gateway locally (SQLite, in-process limits/caches, demo config)
	AEGIS_BOOTSTRAP_API_KEY=$(DEV_KEY) AEGIS_ADMIN_API_KEY=$(ADMIN_KEY) AEGIS_LOG_JSON=false \
	$(RUN) aegis serve --port $(PORT) --config $(CONFIG)

.PHONY: mock
mock: ## Run the mock LLM upstream on :9000 (OpenAI + Anthropic protocols)
	$(RUN) aegis mock-server --port 9000

.PHONY: check-config
check-config: ## Validate a gateway config (CONFIG=...)
	$(RUN) aegis check-config $(CONFIG)

.PHONY: request
request: ## Send one chat request to the local gateway
	curl -sS localhost:$(PORT)/v1/chat/completions -H "Authorization: Bearer $(DEV_KEY)" \
	  -H 'Content-Type: application/json' \
	  -d '{"model": "smart", "messages": [{"role": "user", "content": "Hello from aegis!"}]}' | python3 -m json.tool

# ----------------------------------------------------------------------------------------------- containers
.PHONY: up
up: ## Full stack: gateway + Redis + Postgres + mock upstream + Prometheus + Grafana
	docker compose up -d --build

.PHONY: up-deps
up-deps: ## Only Redis and Postgres (for integration tests / local runs)
	docker compose up -d redis postgres

.PHONY: up-observability
up-observability: ## Full stack + OpenTelemetry collector + Jaeger
	AEGIS_OTEL_ENABLED=true docker compose --profile observability up -d --build

.PHONY: loadtest
loadtest: ## k6 load test against the compose stack
	docker compose --profile loadtest run --rm k6

.PHONY: down
down: ## Stop everything
	docker compose --profile observability --profile loadtest down

.PHONY: clean
clean: ## Remove caches and local state
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov aegis.db aegis.db-*
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
