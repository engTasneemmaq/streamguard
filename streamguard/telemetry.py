from __future__ import annotations

import json
import math
import time
import uuid
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TraceSpan:
    trace_id: str
    span_id: str
    timestamp_unix: float
    endpoint: str
    provider: str
    model: str
    status: str
    cache_hit: bool
    failover_attempts: int
    ttft_ms: float
    total_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    guardrail_events: list[str] = field(default_factory=list)
    error: str | None = None


class TelemetryStore:
    """In-memory metrics + OpenTelemetry-style JSONL span recorder."""

    def __init__(self, max_recent_spans: int = 200, log_path: str | None = None) -> None:
        self._recent: deque[TraceSpan] = deque(maxlen=max_recent_spans)
        self._log_path = Path(log_path) if log_path else None

        self.requests_total: dict[tuple[str, str], int] = defaultdict(int)
        self.failovers_total: int = 0
        self.cache_hits_total: int = 0
        self.cache_misses_total: int = 0
        self.guardrail_blocks_total: dict[str, int] = defaultdict(int)
        self.guardrail_redactions_total: dict[str, int] = defaultdict(int)
        self.rate_limited_total: int = 0
        self.total_cost_usd: float = 0.0
        self.tokens_total: dict[str, int] = defaultdict(int)
        self._ttft_samples: deque[float] = deque(maxlen=1000)
        self._latency_samples: deque[float] = deque(maxlen=1000)

    @staticmethod
    def new_ids() -> tuple[str, str]:
        return uuid.uuid4().hex, uuid.uuid4().hex[:16]

    def record_span(self, span: TraceSpan) -> None:
        self._recent.append(span)
        self.requests_total[(span.provider, span.status)] += 1
        if span.failover_attempts > 0:
            self.failovers_total += span.failover_attempts
        if span.cache_hit:
            self.cache_hits_total += 1
        elif span.status == "ok":
            self.cache_misses_total += 1

        self.total_cost_usd += span.estimated_cost_usd
        self.tokens_total["prompt"] += span.prompt_tokens
        self.tokens_total["completion"] += span.completion_tokens

        if span.ttft_ms > 0:
            self._ttft_samples.append(span.ttft_ms)
        if span.total_latency_ms > 0:
            self._latency_samples.append(span.total_latency_ms)

        if self._log_path is not None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(span), ensure_ascii=False) + "\n")

    def record_guardrail_block(self, rule: str) -> None:
        self.guardrail_blocks_total[rule] += 1

    def record_guardrail_redactions(self, rules: list[str]) -> None:
        for rule in rules:
            self.guardrail_redactions_total[rule] += 1

    def record_rate_limit(self) -> None:
        self.rate_limited_total += 1

    def recent_spans(self, limit: int = 25) -> list[dict[str, Any]]:
        items = list(self._recent)[-limit:]
        items.reverse()
        return [asdict(s) for s in items]

    @staticmethod
    def _percentile(values: list[float], pct: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
        return round(ordered[idx], 2)

    def summary(self) -> dict[str, Any]:
        ttft = list(self._ttft_samples)
        lat = list(self._latency_samples)
        total_req = sum(self.requests_total.values())
        cache_denom = self.cache_hits_total + self.cache_misses_total
        return {
            "total_requests": total_req,
            "failovers_total": self.failovers_total,
            "cache_hit_rate": round(self.cache_hits_total / cache_denom, 4) if cache_denom else 0.0,
            "rate_limited_total": self.rate_limited_total,
            "guardrail_blocks_total": sum(self.guardrail_blocks_total.values()),
            "guardrail_redactions_total": sum(self.guardrail_redactions_total.values()),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "tokens_prompt": self.tokens_total["prompt"],
            "tokens_completion": self.tokens_total["completion"],
            "ttft_ms": {
                "p50": self._percentile(ttft, 50),
                "p95": self._percentile(ttft, 95),
                "p99": self._percentile(ttft, 99),
            },
            "latency_ms": {
                "p50": self._percentile(lat, 50),
                "p95": self._percentile(lat, 95),
                "p99": self._percentile(lat, 99),
            },
        }

    def render_prometheus(self) -> str:
        lines = [
            "# HELP streamguard_requests_total Total gateway requests by provider and status",
            "# TYPE streamguard_requests_total counter",
        ]
        for (provider, status), count in sorted(self.requests_total.items()):
            lines.append(
                f'streamguard_requests_total{{provider="{provider}",status="{status}"}} {count}'
            )

        lines.extend(
            [
                "# HELP streamguard_failovers_total Total provider failover attempts",
                "# TYPE streamguard_failovers_total counter",
                f"streamguard_failovers_total {self.failovers_total}",
                "# HELP streamguard_cache_hits_total Total response cache hits",
                "# TYPE streamguard_cache_hits_total counter",
                f"streamguard_cache_hits_total {self.cache_hits_total}",
                "# HELP streamguard_cache_misses_total Total response cache misses",
                "# TYPE streamguard_cache_misses_total counter",
                f"streamguard_cache_misses_total {self.cache_misses_total}",
                "# HELP streamguard_rate_limited_total Total requests rejected by rate limiter",
                "# TYPE streamguard_rate_limited_total counter",
                f"streamguard_rate_limited_total {self.rate_limited_total}",
                "# HELP streamguard_cost_usd_total Estimated upstream inference cost in USD",
                "# TYPE streamguard_cost_usd_total counter",
                f"streamguard_cost_usd_total {self.total_cost_usd:.6f}",
            ]
        )

        lines.append("# HELP streamguard_guardrail_blocks_total Requests blocked by guardrails")
        lines.append("# TYPE streamguard_guardrail_blocks_total counter")
        for rule, count in sorted(self.guardrail_blocks_total.items()):
            lines.append(f'streamguard_guardrail_blocks_total{{rule="{rule}"}} {count}')

        lines.append("# HELP streamguard_guardrail_redactions_total Guardrail redactions applied")
        lines.append("# TYPE streamguard_guardrail_redactions_total counter")
        for rule, count in sorted(self.guardrail_redactions_total.items()):
            lines.append(f'streamguard_guardrail_redactions_total{{rule="{rule}"}} {count}')

        stats = self.summary()
        lines.extend(
            [
                "# HELP streamguard_ttft_ms_quantile Time-to-first-token quantiles in milliseconds",
                "# TYPE streamguard_ttft_ms_quantile gauge",
                f'streamguard_ttft_ms_quantile{{quantile="0.5"}} {stats["ttft_ms"]["p50"]}',
                f'streamguard_ttft_ms_quantile{{quantile="0.95"}} {stats["ttft_ms"]["p95"]}',
                f'streamguard_ttft_ms_quantile{{quantile="0.99"}} {stats["ttft_ms"]["p99"]}',
                "# HELP streamguard_uptime_timestamp_seconds Current telemetry scrape timestamp",
                "# TYPE streamguard_uptime_timestamp_seconds gauge",
                f"streamguard_uptime_timestamp_seconds {time.time():.3f}",
            ]
        )
        return "\n".join(lines) + "\n"
