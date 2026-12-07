# aegis-gateway

**An enterprise LLM API gateway.** Applications get one OpenAI-compatible API in front of Anthropic, OpenAI,
Azure OpenAI and self-hosted models (vLLM, SGLang, TGI, Ollama, ...). The gateway handles routing, failover,
quotas, budgets, caching, guardrails and complete usage accounting, so applications don't have to.

```mermaid
flowchart LR
    App[apps · agents · OpenAI SDK] -->|OpenAI API| GW
    subgraph GW[aegis-gateway · stateless replicas]
      direction LR
      Auth[hashed API keys] --> Guard[guardrails<br/>PII · injection] --> Limits[RPM/TPM + USD budgets<br/>atomic Lua] --> Cache[exact + semantic cache] --> Router[router<br/>breakers · hedging · fallbacks]
    end
    Router --> Anthropic[Anthropic<br/>official SDK]
    Router --> OpenAI[OpenAI / Azure]
    Router --> Local[vLLM · SGLang · Ollama]
    GW --- Redis[(Redis 8<br/>limits · cache · vector sets)]
    GW --- PG[(PostgreSQL<br/>keys · usage ledger)]
    GW --> Obs[Prometheus · Grafana · OpenTelemetry]
```

## Features

| | |
|---|---|
| **Multi-provider routing** | Model groups (virtual models with aliases) over many deployments. Strategies: priority failover, weighted canaries, latency-aware power-of-two-choices on EWMA, least-cost per request, least-busy. |
| **Resilience** | Sliding-window circuit breakers with half-open probes and exponential backoff. `Retry-After` cooldowns. Retries with decorrelated jitter. Cross-model fallbacks. **Request hedging** for tail latency. Whole-request deadlines and time-to-first-token deadlines. Panic mode. |
| **Protocol translation** | Full OpenAI to Anthropic Messages translation via the official SDK: tools and parallel tool results, images and PDFs, structured output, reasoning effort, streaming events, and usage with prompt-cache tokens. Handles the 2026 API changes (`temperature`/`top_p` dropped and reported; no forced tool choice on Opus 5.5/Sonnet 5.5; refusal fallback enabled). |
| **Streaming** | SSE relay that commits to an upstream only after its first chunk. In-band errors after commit. Cancellation-safe settlement when clients disconnect. Usage metered on every stream. |
| **Caching** | Exact (deterministic requests) and **semantic**: embedding similarity within a tenant + conversation-context namespace, Redis 8 vector sets with exact re-verification, and static embeddings that take microseconds. Cache hits are replayed as SSE. |
| **Quotas and budgets** | Per-key and per-tenant requests/min and tokens/min plus USD budgets (daily/monthly/total), reserved atomically in one Redis Lua script and settled to actual usage. Works on Redis Cluster. OpenAI-style rate-limit headers. |
| **Guardrails** | PII and secret detection with checksum validators. Modes: redact, **reversible pseudonymisation** (restored in responses, including split across stream chunks), or block. Prompt-injection scoring that includes invisible Unicode-tag smuggling. Optional **LLM judge** that runs in parallel with the request. |
| **Control plane** | Hashed API keys (HMAC + pepper) with cross-replica revocation. Admin API for tenants, keys, usage reports, spend and deployment health. YAML config with `${ENV}` secrets and **validated hot reload**. |
| **Observability** | Prometheus metrics, including direct *gateway overhead*. OpenTelemetry traces with GenAI semantic conventions. JSON logs with request IDs. A provisioned Grafana dashboard and alert rules. |
| **Operations** | Docker, docker-compose (Redis, PostgreSQL, mock upstream, Prometheus, Grafana, Jaeger, k6), Kubernetes manifests (HPA, PDB, hardened pod security), Alembic migrations, CI with real Redis and PostgreSQL. |

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). No API keys are needed: the demo config uses built-in mock providers.

```bash
make setup
make test        # ~10 s: unit + in-process end-to-end tests
make smoke       # real processes over real HTTP (mock upstream speaking OpenAI + Anthropic protocols)
make dev         # gateway on :8080 with configs/demo.yaml (SQLite, in-process limits/caches)
make request     # one chat completion through it
```

Full stack with Redis, PostgreSQL, a mock upstream, Prometheus and Grafana:

```bash
docker compose up -d --build            # gateway :8080 · Grafana :3000 · Prometheus :9090
docker compose --profile loadtest run --rm k6
```

To use real providers, set `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` and `AEGIS_CONFIG_PATH=configs/gateway.yaml`
(see `.env.example`).

## Using it

Any OpenAI client works. Point it at the gateway with a gateway-issued key:

```python
from openai import OpenAI   # pip install openai (client side)

client = OpenAI(base_url="http://localhost:8080/v1", api_key="ag-dev-local00000000000000000000000000000000000")
stream = client.chat.completions.create(
    model="claude-opus-5-5",              # a model group or alias from the gateway config
    messages=[{"role": "user", "content": "Summarise our refund policy in two sentences."}],
    stream=True,
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="")
```

Response headers explain every decision: `x-aegis-model-group`, `x-aegis-deployment`, `x-aegis-attempts`,
`x-aegis-fallback`, `x-aegis-hedged`, `x-aegis-cache` (`hit-exact` / `hit-semantic` / `miss`),
`x-aegis-cost-usd`, `x-aegis-dropped-params`, `x-aegis-pii`, `x-aegis-guardrail`, `x-ratelimit-*` and
`x-request-id`. Clients can bypass the cache with `x-aegis-cache: off` or force semantic caching with
`x-aegis-cache: semantic`.

Manage tenants and keys with the CLI (`aegis create-key --tenant acme --rpm 600 --budget-usd 100`) or the admin
API (`/admin/tenants`, `/admin/keys`, `/admin/usage`, `/admin/spend`, `/admin/deployments`,
`/admin/config/reload`). See [docs/operations.md](docs/operations.md).

## Configuration

```yaml
providers:
  anthropic: {type: anthropic, api_key: ${ANTHROPIC_API_KEY}}
  openai:    {type: openai, base_url: https://api.openai.com/v1, api_key: ${OPENAI_API_KEY}}
  local:     {type: openai, base_url: http://vllm:8000/v1}

models:
  - name: smart
    aliases: [claude-opus-5-5]
    strategy: least-latency          # priority | weighted | least-latency | least-cost | least-busy
    deployments:
      - {provider: anthropic, model: claude-opus-5-5}
      - {provider: openai, model: gpt-5, weight: 2}
    fallbacks: [local-fallback]
    retries: 2
    timeout_s: 600
    ttft_timeout_s: 60
    hedge_after_ms: 1500
    semantic_cache: true

cache:
  exact: {enabled: true, mode: deterministic}
  semantic: {enabled: true, threshold: 0.95, embedder: {type: model2vec, model: minishlab/potion-base-8M}}

guardrails:
  pii: {mode: pseudonymize}         # off | log | redact | pseudonymize | block
  injection: {mode: block, judge: {model: guard-model, threshold: 0.5}}

limits: {default_key_rpm: 600, default_key_tpm: 2000000}
```

Full examples: [configs/demo.yaml](configs/demo.yaml) (offline) and [configs/gateway.yaml](configs/gateway.yaml)
(production style). Infrastructure settings are `AEGIS_*` environment variables
([src/aegis/settings.py](src/aegis/settings.py), [.env.example](.env.example)).

## How it is tested

* **89 tests** run in ~10 s with no services: config validation, every guardrail detector and mode, the limiter
  semantics, routing, provider adapters, caches, storage and the HTTP API end to end. Highlights:
  * the limiter tests run against both the in-process implementation and the **Redis Lua scripts** (fakeredis
    with a real Lua interpreter);
  * routing tests cover breakers, cooldowns, hedging, fallbacks, deadlines and TTFT failover;
  * provider adapters are tested against a protocol-faithful mock server: the **real Anthropic SDK** and the
    real OpenAI HTTP client, in-process;
  * the end-to-end API tests use Alembic migrations on SQLite.
* **Integration tests** (`make test-integration`, in CI with service containers) run against real Redis 8 (Lua
  scripts, vector sets) and PostgreSQL (migrations, reports).
* **Smoke test** (`make smoke`, in CI): real processes over real HTTP, checking:
  * the Anthropic SDK path, streaming and the PII round trip;
  * injection blocking and fallback when an upstream is dead;
  * caching, rate limiting and metrics.
* **Load test** (`make loadtest`): k6 scenarios with SLO thresholds. No performance numbers are claimed here;
  measure on your hardware.

Design details are in [docs/architecture.md](docs/architecture.md).

## Project layout

```
src/aegis/
  app.py, cli.py, settings.py, config.py   app factory, `aegis` CLI, env settings, YAML config
  core/        request pipeline (gateway.py), SSE, token estimation, value types
  routing/     router (retries, hedging, fallbacks), strategies, circuit breakers, pricing
  providers/   OpenAI-compatible (httpx), Anthropic (official SDK + translation), mock
  limits/      atomic Redis Lua / in-memory limiter, admission + settlement
  cache/       exact + semantic caches, Redis vector sets, embedders
  guardrails/  PII (validators, pseudonymisation, stream restore), prompt injection, policy engine
  storage/     SQLAlchemy models, Alembic migrations, API keys, usage ledger
  admin/       control-plane API
  mock/        protocol-faithful mock LLM server (OpenAI + Anthropic)
  observability/ metrics, tracing, logging
tests/         unit, in-process e2e, integration (Redis/PostgreSQL)
deploy/        Prometheus (+ alerts), Grafana dashboard, OTel collector, Kubernetes
loadtest/      k6 scenarios
```

## License

MIT
