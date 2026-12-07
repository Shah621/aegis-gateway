// k6 load test for aegis-gateway (OpenAI-compatible API).
//   docker compose --profile loadtest run --rm k6
//   k6 run -e GATEWAY_URL=http://localhost:8080 -e API_KEY=ag-dev-... -e MODEL=smart loadtest/chat.js
// Scenarios: steady non-streaming traffic, streaming traffic, and a cache-friendly burst. Thresholds encode the
// SLOs; run against the mock upstream to measure the gateway itself (x-aegis-* headers, aegis_gateway_overhead_seconds).
import http from "k6/http";
import { check } from "k6";
import { Trend, Rate } from "k6/metrics";

const BASE = __ENV.GATEWAY_URL || "http://localhost:8080";
const KEY = __ENV.API_KEY || "ag-dev-demo0000000000000000000000000000000000";
const MODEL = __ENV.MODEL || "smart";
const HEADERS = { "Content-Type": "application/json", Authorization: `Bearer ${KEY}` };

const ttfb = new Trend("chat_ttfb_ms", true);
const cacheHits = new Rate("cache_hit_rate");
const failovers = new Rate("failover_rate");

export const options = {
  scenarios: {
    steady: { executor: "constant-arrival-rate", rate: 50, timeUnit: "1s", duration: "1m", preAllocatedVUs: 50, maxVUs: 200, exec: "chat" },
    streaming: { executor: "constant-vus", vus: 20, duration: "1m", exec: "stream", startTime: "5s" },
    cached: { executor: "per-vu-iterations", vus: 10, iterations: 50, exec: "cached", startTime: "10s" },
  },
  thresholds: {
    http_req_failed: ["rate<0.01"],
    "http_req_duration{scenario:steady}": ["p(95)<2000"],
    chat_ttfb_ms: ["p(95)<1500"],
  },
};

function body(content, extra = {}) {
  return JSON.stringify({ model: MODEL, messages: [{ role: "user", content }], max_tokens: 128, ...extra });
}

export function chat() {
  const res = http.post(`${BASE}/v1/chat/completions`, body(`question ${__VU}-${__ITER}`), { headers: HEADERS });
  check(res, { "status 200": (r) => r.status === 200 });
  ttfb.add(res.timings.waiting);
  failovers.add(res.headers["X-Aegis-Attempts"] && res.headers["X-Aegis-Attempts"] !== "1");
}

export function stream() {
  const res = http.post(`${BASE}/v1/chat/completions`, body(`stream ${__VU}-${__ITER}`, { stream: true }), { headers: HEADERS });
  check(res, { "stream ok": (r) => r.status === 200 && r.body.includes("[DONE]") });
  ttfb.add(res.timings.waiting);
}

export function cached() {
  const res = http.post(`${BASE}/v1/chat/completions`, body("what are your opening hours?", { temperature: 0 }), { headers: HEADERS });
  check(res, { "cached ok": (r) => r.status === 200 });
  cacheHits.add((res.headers["X-Aegis-Cache"] || "").startsWith("hit"));
}
