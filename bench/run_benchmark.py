"""Reproducible latency and throughput benchmark for StreamGuard."""

from __future__ import annotations

import asyncio
import json
import math
import time
from pathlib import Path

from streamguard.config import GatewayConfig
from streamguard.router import StreamRouter


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 3)


async def run_scenario(
    label: str,
    router: StreamRouter,
    prompts: list[str],
    concurrency: int = 12,
    use_cache: bool = False,
) -> dict[str, object]:
    sem = asyncio.Semaphore(concurrency)
    ttfts: list[float] = []
    totals: list[float] = []
    failovers = 0
    cache_hits = 0

    async def worker(prompt: str) -> None:
        nonlocal failovers, cache_hits
        async with sem:
            async for ev in router.stream_chat(
                messages=[{"role": "user", "content": prompt}],
                use_cache=use_cache,
            ):
                if ev.kind == "done":
                    ttfts.append(float(ev.metadata["ttft_ms"]))
                    totals.append(float(ev.metadata["total_latency_ms"]))
                    failovers += int(ev.metadata["failover_attempts"])
                    if ev.metadata["cache_hit"]:
                        cache_hits += 1

    started = time.perf_counter()
    await asyncio.gather(*(worker(p) for p in prompts))
    elapsed_s = time.perf_counter() - started
    rps = round(len(prompts) / elapsed_s, 1)

    return {
        "scenario": label,
        "requests": len(prompts),
        "concurrency": concurrency,
        "throughput_rps": rps,
        "ttft_p50_ms": percentile(ttfts, 50),
        "ttft_p95_ms": percentile(ttfts, 95),
        "latency_p50_ms": percentile(totals, 50),
        "latency_p95_ms": percentile(totals, 95),
        "cache_hits": cache_hits,
        "failovers": failovers,
    }


async def main() -> None:
    cfg = GatewayConfig(simulate_latency=False, failure_threshold=3, recovery_timeout_s=30.0)
    router = StreamRouter(cfg)

    unique_prompts = [f"Explain latency routing strategy case #{i}" for i in range(120)]
    repeated_prompts = [f"Explain hybrid retrieval topic #{i % 10}" for i in range(120)]

    results = [
        await run_scenario(
            "cold_streaming_no_cache", router, unique_prompts, use_cache=False
        )
    ]

    # Warm + hot cache benchmark
    router.cache.clear()
    results.append(
        await run_scenario(
            "warm_cache_90pct_repeat", router, repeated_prompts, use_cache=True
        )
    )

    # Primary outage failover benchmark
    router.cache.clear()
    router.set_fault("primary-gpt4o", "outage_503")
    failover_prompts = [f"Circuit breaker failover test #{i}" for i in range(120)]
    results.append(
        await run_scenario(
            "primary_503_circuit_failover", router, failover_prompts, use_cache=False
        )
    )

    # Streaming PII redaction overhead benchmark
    router.set_fault("primary-gpt4o", "healthy")
    router.set_fault("primary-gpt4o", "pii_leak")
    pii_prompts = [f"Support ticket lookup #{i}" for i in range(120)]
    results.append(
        await run_scenario(
            "midstream_pii_redaction", router, pii_prompts, use_cache=False
        )
    )

    out_path = Path(__file__).resolve().parent / "benchmark_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
