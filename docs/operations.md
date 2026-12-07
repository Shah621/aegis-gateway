# Operations runbook

## Deploy

| setting | production value |
|---|---|
| `AEGIS_ENVIRONMENT` | `prod`. Startup refuses the default key pepper. |
| `AEGIS_KEY_PEPPER` | 32+ random bytes, stored in a secret manager. Rotating it invalidates every API key. |
| `AEGIS_ADMIN_API_KEY` | A long random token. Without it the admin API is disabled (404). |
| `AEGIS_DATABASE_URL` | `postgresql+asyncpg://...`. Migrations run automatically, serialised by an advisory lock. |
| `AEGIS_REDIS_URL` | Required for more than one replica or worker: limits, caches and key invalidation are shared through it. |
| `AEGIS_OTEL_ENABLED` / `AEGIS_OTEL_ENDPOINT` | Send traces to your OTLP/HTTP collector. |

Kubernetes: `kubectl apply -k deploy/k8s`. This creates 3 replicas, an HPA on CPU, a PDB, topology spread, a
read-only root filesystem and non-root UID 10001. Create the `aegis-secrets` secret first (see
`deploy/k8s/kustomization.yaml`). Terminate TLS at your ingress.

## Keys, tenants and budgets

```bash
# CLI (talks to AEGIS_DATABASE_URL directly)
aegis create-key --tenant acme --name backend --model claude-opus-5-5 --rpm 600 --tpm 2000000 --budget-usd 500

# Admin API
curl -X POST $GW/admin/tenants -H "Authorization: Bearer $ADMIN" -d '{"name": "acme", "budget_usd": 2000, "budget_period": "monthly"}'
curl -X POST $GW/admin/keys -H "Authorization: Bearer $ADMIN" -d '{"tenant": "acme", "name": "svc", "rpm": 300}'
curl -X POST $GW/admin/keys/$KEY_ID/revoke -H "Authorization: Bearer $ADMIN"   # effective on all replicas at once
curl "$GW/admin/usage?group_by=model&since=2026-12-01T00:00:00Z" -H "Authorization: Bearer $ADMIN"
curl "$GW/admin/spend?tenant_id=$TENANT&period=monthly" -H "Authorization: Bearer $ADMIN"
```

Limits apply per key and per tenant; both must pass. Budgets reserve the *estimated* cost (requested
`max_tokens` at list price) and settle to the actual cost. Encourage clients to send realistic `max_tokens`
values so a key close to its budget is not rejected early.

## Config changes

Edit the YAML (the ConfigMap in Kubernetes). Each replica picks the change up within
`AEGIS_CONFIG_RELOAD_INTERVAL_S` seconds, or immediately via `POST /admin/config/reload`. An invalid file is
rejected: the running config stays, the error is logged, and `aegis_config_reloads_total{result="rejected"}`
increments. Validate locally first with `aegis check-config path.yaml`.

## Incidents

| symptom | look at | action |
|---|---|---|
| `AegisCircuitOpen` | `GET /admin/deployments`: `last_error`, `failures` | Usually an upstream outage or bad credentials (`auth`). Traffic already moves to healthy deployments and fallbacks. Fix the credentials and reload. |
| 429 `upstream_rate_limited` | `aegis_upstream_attempts_total{outcome="rate_limit"}` | The provider quota is exhausted. Add deployments (another region or account) or lower client rate limits. |
| 429 `rate_limit_exceeded` / `budget_exceeded` | `aegis_rate_limited_total{scope}` | Expected enforcement. Raise the key or tenant limits if legitimate. |
| `AegisGatewayOverheadHigh` | CPU, `aegis_in_flight_requests` | Scale replicas. Check for large PII-redacted bodies (regex cost grows with prompt size) and for semantic-cache embedding latency. |
| `AegisUsageRecordsDropped` | database health | The ledger queue overflowed because the database is slow or down. Spend counters in Redis stay correct; the ledger has gaps. |
| streams end with `upstream_stream_error` | traces, `aegis_upstream_attempts_total` | The upstream failed after the first byte, which cannot be retried transparently. Clients should retry. |

## Capacity

The gateway is CPU-light (JSON, SSE and regex). Most of its time goes to waiting on upstreams, so one worker
holds thousands of concurrent streams. Size replicas on CPU (HPA at 65%) and measure your own overhead with
`make loadtest` against the mock upstream (`aegis_gateway_overhead_seconds`, x-aegis-* headers). No numbers
are claimed in this repository.
