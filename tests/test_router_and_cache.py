from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from streamguard.config import GatewayConfig
from streamguard.router import GatewayError, StreamRouter


@pytest.mark.asyncio
async def test_failover_routes_to_secondary_and_opens_primary_breaker() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        trace_file = Path(tmp_dir) / "traces.jsonl"
        cfg = GatewayConfig(
            simulate_latency=False,
            failure_threshold=2,
            recovery_timeout_s=30.0,
            trace_log_path=str(trace_file),
        )
        router = StreamRouter(cfg)
        router.set_fault("primary-gpt4o", "outage_503")

        for i in range(3):
            done_meta = {}
            async for ev in router.stream_chat(
                messages=[{"role": "user", "content": f"Failover query {i}"}],
                use_cache=False,
            ):
                if ev.kind == "done":
                    done_meta = ev.metadata
            assert done_meta["provider"] == "secondary-claude"
            assert done_meta["failover_attempts"] == 1

        statuses = {s["name"]: s for s in router.provider_statuses()}
        assert statuses["primary-gpt4o"]["breaker_state"] == "open"
        assert statuses["secondary-claude"]["total_successes"] == 3
        assert trace_file.exists()
        assert len(trace_file.read_text(encoding="utf-8").strip().splitlines()) == 3


@pytest.mark.asyncio
async def test_cache_hit_skips_upstream_and_zeroes_cost() -> None:
    cfg = GatewayConfig(simulate_latency=False)
    router = StreamRouter(cfg)
    messages = [{"role": "user", "content": "Explain hybrid RAG retrieval"}]

    first_meta = {}
    async for ev in router.stream_chat(messages=messages, use_cache=True):
        if ev.kind == "done":
            first_meta = ev.metadata
    assert first_meta["cache_hit"] is False
    assert first_meta["estimated_cost_usd"] > 0

    second_meta = {}
    async for ev in router.stream_chat(messages=messages, use_cache=True):
        if ev.kind == "done":
            second_meta = ev.metadata
    assert second_meta["cache_hit"] is True
    assert second_meta["estimated_cost_usd"] == 0.0
    assert router.cache.hits == 1


@pytest.mark.asyncio
async def test_midstream_pii_leak_redacted_before_client_receives_tokens() -> None:
    cfg = GatewayConfig(simulate_latency=False)
    router = StreamRouter(cfg)
    router.set_fault("primary-gpt4o", "pii_leak")

    parts: list[str] = []
    meta = {}
    async for ev in router.stream_chat(
        messages=[{"role": "user", "content": "Check ticket status"}],
        use_cache=False,
    ):
        if ev.kind == "delta":
            parts.append(ev.content)
        elif ev.kind == "done":
            meta = ev.metadata

    output = "".join(parts)
    assert "ops@internal-corp.example" not in output
    assert "+962 79 555 0199" not in output
    assert "sk-liveSecretToken99887766" not in output
    assert "[REDACTED_EMAIL]" in output
    assert "[REDACTED_PHONE]" in output
    assert "[REDACTED_SECRET]" in output
    assert any(e.startswith("output_redacted:") for e in meta["guardrail_events"])


@pytest.mark.asyncio
async def test_all_providers_down_raises_503() -> None:
    cfg = GatewayConfig(simulate_latency=False)
    router = StreamRouter(cfg)
    for name in router.provider_order:
        router.set_fault(name, "outage_503")

    with pytest.raises(GatewayError) as exc_info:
        async for _ in router.stream_chat(
            messages=[{"role": "user", "content": "Hello"}],
            use_cache=False,
        ):
            pass
    assert exc_info.value.status_code == 503
