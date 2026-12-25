# StreamGuard

[![CI](https://github.com/engTasneemmaq/streamguard/actions/workflows/ci.yml/badge.svg)](https://github.com/engTasneemmaq/streamguard/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Playground-GitHub%20Pages-0284c7)](https://engtasneemmaq.github.io/streamguard/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab)](https://www.python.org/)

Real-time streaming LLM gateway built in Python and FastAPI. It sits between client applications and upstream model providers to handle multi-provider failover, sliding-window PII redaction mid-stream, bilingual English/Arabic prompt-injection blocking, bounded LRU+TTL caching, per-tenant rate limiting, and Prometheus + OpenTelemetry-style observability.

**Live interactive playground:** [engtasneemmaq.github.io/streamguard](https://engtasneemmaq.github.io/streamguard/)

## Why I built this

When shipping streaming LLM features, most production failures are systems problems rather than prompt problems: an upstream provider throws `429` or `503` mid-traffic, sensitive emails or API keys get echoed across split SSE token boundaries, or latency regressions go unnoticed because nobody tracks time-to-first-token (TTFT) separately from total response time.

StreamGuard packages these gateway controls into a clean, testable FastAPI service with Docker and Kubernetes manifests ready to deploy.

## Architecture

```text
Client (SSE / WebSocket / JSON)
        |
        v
[Token-Bucket Rate Limiter]  --> 429 Retry-After
        |
        v
[EN / AR Input Guardrails]   --> 400 Prompt-Injection Block / PII Redaction
        |
        v
[Bounded LRU + TTL Cache]    --> Cache Hit (0 upstream cost)
        | (miss)
        v
[Failover Router + 3-State Circuit Breakers]
  |-- primary-gpt4o     (closed / open / half_open)
  |-- secondary-claude  (automatic failover on 429 / 503 / timeout)
  |-- fallback-local
        |
        v
[Sliding-Window Mid-Stream Redactor]  (catches secrets split across token chunks)
        |
        v
[Prometheus /metrics + OTel-Style JSONL Trace Spans]
```

## Key capabilities

- **OpenAI-compatible streaming API & WebSockets:** `POST /v1/chat/completions` (`stream=true` SSE and non-streaming JSON) plus `WS /ws/stream`.
- **Three-state circuit breakers:** Per-provider `closed -> open -> half_open -> closed` breakers with single-probe recovery and live fault injection (`POST /admin/faults`) for chaos testing.
- **Mid-stream EN/AR guardrails:** Blocks English and Arabic prompt injection on input, and runs a sliding-window redactor on streaming chunks so emails, phone numbers (including `+962`), API keys, and Luhn-validated credit cards are masked even when split across multiple tokens.
- **Observability out of the box:** Prometheus text exposition at `GET /metrics`, structured trace spans at `GET /v1/telemetry` (optional JSONL sink via `SG_TRACE_LOG_PATH`), and `/healthz` + `/readyz` Kubernetes probes.
- **Cloud-native deployment:** Multi-stage non-root `Dockerfile`, `docker-compose.yml`, and Kubernetes manifests under `k8s/` (`ConfigMap`, `Deployment` with securityContext and probes, `Service`, and `HorizontalPodAutoscaler`).

## Reproducible gateway overhead benchmarks

Measured locally with `python -m bench.run_benchmark` (120 concurrent async requests per scenario, concurrency=12, `SG_SIMULATE_LATENCY=0` to isolate gateway overhead):

| Scenario | Throughput (req/s) | TTFT P50 (ms) | TTFT P95 (ms) | Total P50 (ms) | Total P95 (ms) | Cache Hits | Failovers |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cold_streaming_no_cache` | 3,052.1 | 0.06 | 0.19 | 0.20 | 0.57 | 0 | 0 |
| `warm_cache_90pct_repeat` | 22,683.9 | 0.02 | 0.05 | 0.02 | 0.19 | 110 / 120 | 0 |
| `primary_503_circuit_failover` | 3,402.3 | 0.05 | 0.18 | 0.20 | 0.48 | 0 | 120 / 120 |
| `midstream_pii_redaction` | 3,360.1 | 0.08 | 0.20 | 0.26 | 0.50 | 0 | 0 |

Mid-stream sliding-window PII redaction adds less than `0.1 ms` at P50, and primary-provider failover handles 100% of requests with zero client-facing errors.

## Quick start

### Run locally

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
uvicorn streamguard.app:app --reload --port 8000
```

Open `http://127.0.0.1:8000` for the live streaming console, `http://127.0.0.1:8000/docs` for OpenAPI docs, or `http://127.0.0.1:8000/metrics` for Prometheus metrics.

To connect a real OpenAI-compatible upstream provider instead of deterministic local replay, set `OPENAI_BASE_URL` and `OPENAI_API_KEY`.

### Run with Docker or Kubernetes

```bash
# Docker Compose
docker compose up --build

# Kubernetes (ConfigMap, Deployment, Service, HPA)
kubectl apply -f k8s/
```

### Run tests, lint, and benchmarks

```bash
ruff check streamguard tests bench
pytest -v
python -m bench.run_benchmark
```

## Example request

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Explain hybrid RAG retrieval"}],
    "stream": true
  }'
```

Inject a simulated primary outage to watch automatic failover and circuit opening:

```bash
curl -X POST http://127.0.0.1:8000/admin/faults \
  -H "Content-Type: application/json" \
  -d '{"provider": "primary-gpt4o", "mode": "outage_503"}'
```
