from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    model: str
    input_cost_per_1k: float
    output_cost_per_1k: float
    base_ttft_ms: float = 28.0
    per_token_ms: float = 4.0
    api_base: str | None = None
    api_key_env: str | None = None


@dataclass
class GatewayConfig:
    providers: list[ProviderSpec] = field(
        default_factory=lambda: [
            ProviderSpec(
                name="primary-gpt4o",
                model="gpt-4o-mini",
                input_cost_per_1k=0.00015,
                output_cost_per_1k=0.00060,
                base_ttft_ms=22.0,
                per_token_ms=3.5,
                api_base=os.getenv("OPENAI_BASE_URL"),
                api_key_env="OPENAI_API_KEY",
            ),
            ProviderSpec(
                name="secondary-claude",
                model="claude-3-5-haiku",
                input_cost_per_1k=0.00080,
                output_cost_per_1k=0.00400,
                base_ttft_ms=34.0,
                per_token_ms=4.5,
            ),
            ProviderSpec(
                name="fallback-local",
                model="llama-3.1-8b-local",
                input_cost_per_1k=0.00005,
                output_cost_per_1k=0.00010,
                base_ttft_ms=14.0,
                per_token_ms=2.0,
            ),
        ]
    )
    failure_threshold: int = int(os.getenv("SG_CB_FAILURE_THRESHOLD", "3"))
    recovery_timeout_s: float = float(os.getenv("SG_CB_RECOVERY_SECONDS", "15.0"))
    cache_max_entries: int = int(os.getenv("SG_CACHE_MAX_ENTRIES", "512"))
    cache_ttl_s: float = float(os.getenv("SG_CACHE_TTL_SECONDS", "300.0"))
    rate_limit_rps: float = float(os.getenv("SG_RATE_LIMIT_RPS", "20.0"))
    rate_limit_burst: int = int(os.getenv("SG_RATE_LIMIT_BURST", "40"))
    trace_log_path: str | None = os.getenv("SG_TRACE_LOG_PATH")
    simulate_latency: bool = os.getenv("SG_SIMULATE_LATENCY", "1") != "0"
