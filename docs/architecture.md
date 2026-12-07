# Architecture

aegis-gateway sits between applications and LLM providers. Clients speak one protocol, the OpenAI Chat
Completions / Embeddings API. Behind it, the gateway does five things:

- routes each request to a provider deployment;
- enforces quotas and budgets;
- caches responses;
- applies guardrails;
- meters every token.

The gateway itself is stateless. Shared state lives in Redis (limits, caches, vector index) and PostgreSQL
(API keys, the usage ledger), so it scales horizontally.

```mermaid
flowchart LR
    C[client / OpenAI SDK] -->|/v1/chat/completions| A[auth: hashed API keys<br/>TTL cache + pub/sub invalidation]
    A --> G[input guardrails<br/>blocked terms · size · injection · PII]
    G --> L[admission<br/>RPM/TPM buckets + USD budget reservation<br/>one atomic Redis Lua call]
    L --> K{cache<br/>exact → semantic}
    K -->|hit| O
    K -->|miss| R[router<br/>strategy · retries · hedging · fallbacks · deadline]
    R --> P1[OpenAI-compatible<br/>httpx pool]
    R --> P2[Anthropic<br/>official SDK + translation]
    R --> P3[mock]
    G -. parallel .-> J[LLM judge<br/>optional]
    R --> O[output guardrails<br/>placeholder restore · redaction]
    O --> S[settle limits · cost · ledger · metrics · cache store]
    S --> C
```

## Request pipeline (`core/gateway.py`)

1. **Resolve and authorise.** The model name or alias maps to a *model group*. The key's `allowed_models` is
   checked.
2. **Input guardrails** run before anything leaves the gateway: blocked terms, `max_input_tokens`, the
   prompt-injection score, and PII handling.
3. **Admission.** Token estimate = prompt estimate + requested `max_tokens`. Cost estimate = the most
   expensive deployment of the group at list price. Both are *reserved* across every scope in one atomic
   operation.
4. **Cache.** Exact first, then semantic. A hit refunds the token and budget reservation.
5. **Route** with resilience (below). The optional LLM judge runs **concurrently** with the upstream call.
6. **Output guardrails.** Placeholders are restored and PII the model produced is redacted, for complete and
   streamed responses alike.
7. **Settle.** The reservation is replaced with real usage: a refund, or extra charge as debt. Then the gateway
   computes cost, writes the ledger record, updates metrics and stores the response in the cache.

Everything derived from the YAML config (providers, router, caches, guardrails) lives in an immutable
`Runtime`. A config reload builds a new one and swaps the reference atomically; in-flight requests finish on
the runtime they started with. Old connection pools close after a grace period.

## Routing and resilience (`routing/`)

| mechanism | behaviour |
|---|---|
| strategies | `priority` (failover tiers), `weighted` (Efraimidis–Spirakis weighted permutation, for canaries), `least-latency` (power-of-two-choices on an EWMA latency score inflated by in-flight load; unsampled deployments get explored), `least-cost` (cheapest estimate for *this* request), `least-busy` |
| retries | Client errors (4xx bad request) are returned immediately. Other failures move to the next deployment *without delay*. Repeated attempts on the same deployment back off with decorrelated jitter, capped and never past the deadline. |
| circuit breakers | Sliding-window failure rate (≥ 5 failures and ≥ 50% in 30 s) opens the circuit. After 15 s one half-open probe is let through; repeated failures back off exponentially up to 5 min. Only deployment-level failures count (timeouts, 5xx, connection, auth). |
| cooldowns | A 429 parks the deployment for `Retry-After` (also `retry-after-ms`). |
| panic mode | If *no* deployment is healthy, all are tried rather than failing outright (as in Envoy). |
| fallbacks | When a model group is exhausted, its `fallbacks` groups are tried in order, transitively and without cycles. |
| hedging | With `hedge_after_ms`, a second deployment is started if the first hasn't answered in time. The first answer wins; the loser is cancelled, which releases its slot and its half-open probe. This trades a little extra load for tail latency (Dean & Barroso, *The Tail at Scale*). |
| deadlines | `timeout_s` bounds the whole request across all attempts. `ttft_timeout_s` bounds each streaming attempt's time to first token, so a stuck upstream is abandoned while failover is still possible. |

Streams are retried only **before the first chunk is sent**. An attempt is *committed* once its first chunk
arrives. After that, an upstream failure is reported in-band as an SSE error event followed by `[DONE]`. The
tokens already produced are still metered.

## Protocol translation (`providers/anthropic.py`)

The Anthropic adapter uses the official SDK (`anthropic` 2.x, API version 2026-10-21) with the SDK's own
retries disabled (`max_retries=0`), because the gateway owns retries and deadlines. Notable translation rules:

* `system` / `developer` messages are hoisted into `system`. Later ones become mid-conversation system messages
  on models that support them, and only in positions the API accepts; otherwise they are folded in.
* Consecutive `tool` results are merged into **one** user turn. Anthropic requires this for parallel tool use.
* `temperature` / `top_p` / `top_k` are dropped, since API 2026-10-21 rejects them on every model. They are
  reported in `x-aegis-dropped-params`.
* Models that reject forced `tool_choice` (Opus 5.5, Sonnet 5.5, Fable 5.1+) get `auto` plus an operator
  instruction instead of a 400.
* `response_format: json_schema` becomes `output_config.format`, and `reasoning_effort` becomes
  `output_config.effort`.
* Non-strict tools stream their arguments eagerly. Stop reasons map onto OpenAI finish reasons, and `refusal`
  becomes `content_filter` with `message.refusal`.
* Server-side refusal fallback (`fallbacks: "default"`) is enabled for the models that support it.

OpenAI-compatible upstreams (OpenAI, Azure, vLLM, SGLang, TGI, Ollama, ...) receive the body unchanged, with
unknown fields passed through. Streams always request `stream_options.include_usage`, so every request is
metered. The usage chunk is stripped again unless the client asked for it.

## Caching (`cache/`)

* **Exact.** SHA-256 of the canonical request, minus fields that don't change the answer (`stream`, `user`,
  ...). The key is scoped by **tenant** and model group. By default only deterministic requests are cached
  (`temperature: 0` or a `seed`).
* **Semantic.** The last user message is embedded and compared only with earlier questions in the same
  *context namespace*: tenant + model group + hash of system prompt, history, tools and output format. This
  keeps semantic caching safe in multi-turn conversations, because only the final question may vary. Candidates
  come from an ANN index (Redis 8 vector sets `VADD`/`VSIM`, int8-quantised HNSW) and are verified against the
  stored float32 vector, so quantisation never yields a false hit. Payload keys carry the TTL; dangling vectors
  are removed lazily and namespaces are size-bounded.
* Embedders: `model2vec` static embeddings (microseconds per query, no GPU), any embeddings model group
  (`route`), or dependency-free feature hashing.
* Streaming requests are cached once the stream completes, and cache hits are replayed as SSE. Placeholder
  pseudonyms are cached as-is and restored per request, so one cached answer can serve different users' values.

## Limits and budgets (`limits/`)

One Lua script checks and reserves every scope of a request atomically: key RPM/TPM, tenant RPM/TPM, key
budget, tenant budget. Either all are reserved or none is, so concurrent requests cannot overshoot. Further
properties:

* **Clock and clustering.** The script reads the Redis server clock (no skew between replicas). All keys of a
  request share the tenant hash tag, so it works on Redis Cluster.
* **Settlement.** Unused tokens and cost are refunded. Over-use becomes token debt, which delays the next
  requests: the right back-pressure for long generations.
* **Durability.** Budget counters (micro-USD) expire after their period (daily/monthly/total). After a restart
  or eviction they are re-seeded from the PostgreSQL usage ledger (`SET NX`).
* **Without Redis** an in-process limiter with identical semantics is used, for a single replica.

## Guardrails (`guardrails/`)

* **PII and secrets.** Regex plus validators:
  * Luhn and issuer prefixes for card numbers;
  * ISO 13616 mod-97 for IBANs;
  * SSN area/group/serial rules;
  * `ipaddress` for IPs;
  * token formats for cloud keys, API keys, JWTs and PEM keys.

  Overlaps are resolved by priority, then length. The modes are `log`, `redact`, `pseudonymize` (stable
  placeholders, restored in the response) and `block`.
* **Streaming restoration** holds back only what the next chunk might complete: an unfinished `<<...`, or the
  last ~96 characters when output redaction is on. A placeholder or phone number split across chunks is never
  leaked.
* **Prompt injection.** A weighted noisy-OR over override, extraction, persona, template-token, encoding,
  concealment and exfiltration patterns, plus invisible-text attacks: Unicode tag characters (decoded and
  re-scanned), bidi overrides and zero-width runs. Scans `user` and `tool` content by default, since tool
  results carry indirect injections.
* **LLM judge.** Optional. Any model group can be the judge, and it runs **in parallel** with the main request,
  so it adds no latency in the common case. Non-streaming: the upstream task is cancelled if the verdict says
  block. Streaming: no byte reaches the client before the verdict. It can be configured fail-open or
  fail-closed.

## Storage (`storage/`)

* API keys are `ag-live-<40 base62>` (~238 bits). Only `HMAC-SHA256(pepper, key)` is stored, and the plaintext
  is shown once. Lookups are cached in-process (positive 30 s, negative 5 s). Revocations invalidate the cache
  locally and on every replica via Redis pub/sub.
* The usage ledger is written by a bounded queue and a background batch insert. The hot path never waits on
  the database; overflow is counted, never blocking. `flush()` also waits for in-flight batches, so shutdown
  loses nothing that was submitted.
* Alembic migrations run once before uvicorn forks its workers, under a PostgreSQL advisory lock, so many
  replicas can start at once.

## Observability (`observability/`)

* **Prometheus.** Requests, end-to-end latency, TTFT, **gateway overhead** (total minus upstream time), upstream
  attempts by outcome, tokens, spend, cache events, limiter rejections, guardrail events, fallbacks, hedges,
  circuit state and dropped ledger records. Label sets are bounded: no tenants or keys as labels.
* **OpenTelemetry tracing** with GenAI semantic conventions (`gen_ai.*`). FastAPI 0.165+ creates the server
  span; the gateway adds `chat <model>` spans.
* **Logging.** JSON logs with request-id correlation (`x-request-id` is accepted or generated, and echoed).
* **Dashboards and alerts.** A provisioned Grafana dashboard, plus Prometheus alert rules for error rate, open
  circuits, sustained fallbacks, gateway overhead and ledger loss.

## Known limits and roadmap

* No `/v1/messages` ingress yet. Clients use the OpenAI schema; Anthropic is an upstream, not an ingress.
* No Bedrock/Vertex adapters; Azure and most others work through the OpenAI-compatible adapter.
* The injection classifier is heuristic plus an optional LLM judge. There is no bundled fine-tuned classifier.
* Budgets estimate cost from the deployment's price. With server-side refusal fallback, the cost of a declined
  attempt is not itemised separately.
