from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from streamguard.cache import CacheEntry, ResponseCache
from streamguard.circuit_breaker import CircuitBreaker
from streamguard.config import GatewayConfig
from streamguard.guardrails import StreamingRedactor, inspect_input
from streamguard.providers import FaultPolicy, ModelProvider, ProviderError, estimate_tokens
from streamguard.telemetry import TelemetryStore, TraceSpan


class GatewayError(RuntimeError):
    def __init__(self, status_code: int, code: str, message: str, rule: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.rule = rule


@dataclass
class StreamEvent:
    kind: str  # delta | done
    content: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class StreamRouter:
    """Routes streaming LLM requests with cache, guardrails, and circuit breakers."""

    def __init__(self, config: GatewayConfig | None = None) -> None:
        self.config = config or GatewayConfig()
        self.providers: dict[str, ModelProvider] = {
            spec.name: ModelProvider(spec, simulate_latency=self.config.simulate_latency)
            for spec in self.config.providers
        }
        self.provider_order: list[str] = [spec.name for spec in self.config.providers]
        self.breakers: dict[str, CircuitBreaker] = {
            spec.name: CircuitBreaker(
                name=spec.name,
                failure_threshold=self.config.failure_threshold,
                recovery_timeout_s=self.config.recovery_timeout_s,
            )
            for spec in self.config.providers
        }
        self.cache = ResponseCache(
            max_entries=self.config.cache_max_entries,
            ttl_s=self.config.cache_ttl_s,
        )
        self.telemetry = TelemetryStore(log_path=self.config.trace_log_path)

    def set_fault(self, provider_name: str, mode: str, extra_delay_ms: float = 0.0) -> None:
        if provider_name not in self.providers:
            raise KeyError(f"Unknown provider: {provider_name}")
        allowed = {"healthy", "outage_503", "rate_limit_429", "timeout", "pii_leak"}
        if mode not in allowed:
            raise ValueError(f"Unsupported fault mode: {mode}")
        self.providers[provider_name].fault = FaultPolicy(mode=mode, extra_delay_ms=extra_delay_ms)
        if mode == "healthy":
            self.breakers[provider_name].reset()

    def provider_statuses(self) -> list[dict[str, Any]]:
        out = []
        for name in self.provider_order:
            prov = self.providers[name]
            snap = self.breakers[name].snapshot()
            out.append(
                {
                    "name": name,
                    "model": prov.spec.model,
                    "fault_mode": prov.fault.mode,
                    "extra_delay_ms": prov.fault.extra_delay_ms,
                    "breaker_state": snap.state,
                    "consecutive_failures": snap.consecutive_failures,
                    "total_failures": snap.total_failures,
                    "total_successes": snap.total_successes,
                    "opened_count": snap.opened_count,
                    "retry_after_s": snap.retry_after_s,
                }
            )
        return out

    def _ordered_candidates(self, preferred_provider: str | None) -> list[str]:
        if preferred_provider and preferred_provider in self.providers:
            return [preferred_provider] + [
                n for n in self.provider_order if n != preferred_provider
            ]
        return list(self.provider_order)

    @staticmethod
    def _estimate_cost(
        provider: ModelProvider, prompt_tokens: int, completion_tokens: int
    ) -> float:
        spec = provider.spec
        return (prompt_tokens / 1000.0) * spec.input_cost_per_1k + (
            completion_tokens / 1000.0
        ) * spec.output_cost_per_1k

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float = 0.2,
        use_cache: bool = True,
        preferred_provider: str | None = None,
        endpoint: str = "/v1/chat/completions",
    ) -> AsyncIterator[StreamEvent]:
        started = time.perf_counter()
        trace_id, span_id = self.telemetry.new_ids()

        # 1. Input guardrails across all message contents
        sanitized_messages: list[dict[str, Any]] = []
        input_guardrail_events: list[str] = []
        for msg in messages:
            text = str(msg.get("content", ""))
            check = inspect_input(text)
            if check.blocked:
                rule = check.rule or "prompt_injection"
                self.telemetry.record_guardrail_block(rule)
                self.telemetry.record_span(
                    TraceSpan(
                        trace_id=trace_id,
                        span_id=span_id,
                        timestamp_unix=time.time(),
                        endpoint=endpoint,
                        provider="guardrail",
                        model=model or "auto",
                        status="blocked",
                        cache_hit=False,
                        failover_attempts=0,
                        ttft_ms=round((time.perf_counter() - started) * 1000.0, 2),
                        total_latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                        prompt_tokens=estimate_tokens(text),
                        completion_tokens=0,
                        estimated_cost_usd=0.0,
                        guardrail_events=[f"blocked:{rule}"],
                        error=check.reason,
                    )
                )
                raise GatewayError(400, "guardrail_blocked", check.reason or "Blocked", rule=rule)
            if check.redactions:
                self.telemetry.record_guardrail_redactions(check.redactions)
                input_guardrail_events.extend([f"input_redacted:{r}" for r in check.redactions])
            sanitized_messages.append(
                {"role": msg.get("role", "user"), "content": check.redacted_text}
            )

        prompt_text = " ".join(m["content"] for m in sanitized_messages)
        prompt_tokens = estimate_tokens(prompt_text)

        # 2. Bounded LRU + TTL cache lookup
        cache_key = self.cache.build_key(
            sanitized_messages, model or preferred_provider, temperature
        )
        if use_cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                ttft_ms = round((time.perf_counter() - started) * 1000.0, 2)
                yield StreamEvent(kind="delta", content=cached.response_text)
                total_ms = round((time.perf_counter() - started) * 1000.0, 2)
                span = TraceSpan(
                    trace_id=trace_id,
                    span_id=span_id,
                    timestamp_unix=time.time(),
                    endpoint=endpoint,
                    provider=cached.provider,
                    model=cached.model,
                    status="ok",
                    cache_hit=True,
                    failover_attempts=0,
                    ttft_ms=ttft_ms,
                    total_latency_ms=total_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=cached.completion_tokens,
                    estimated_cost_usd=0.0,
                    guardrail_events=input_guardrail_events,
                )
                self.telemetry.record_span(span)
                yield StreamEvent(
                    kind="done",
                    metadata={
                        "trace_id": trace_id,
                        "provider": cached.provider,
                        "model": cached.model,
                        "cache_hit": True,
                        "failover_attempts": 0,
                        "ttft_ms": ttft_ms,
                        "total_latency_ms": total_ms,
                        "estimated_cost_usd": 0.0,
                        "guardrail_events": input_guardrail_events,
                    },
                )
                return

        # 3. Circuit-breaker failover loop across candidate providers
        candidates = self._ordered_candidates(preferred_provider)
        failover_attempts = 0
        last_error = "No healthy providers available"

        for idx, name in enumerate(candidates):
            breaker = self.breakers[name]
            if not breaker.allow_request():
                failover_attempts += 1
                last_error = f"Circuit open for {name}"
                continue

            provider = self.providers[name]
            redactor = StreamingRedactor()
            assembled_parts: list[str] = []
            ttft_ms: float | None = None

            try:
                async for raw_chunk in provider.stream_completion(sanitized_messages, temperature):
                    safe_piece = redactor.feed(raw_chunk)
                    if safe_piece:
                        if ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - started) * 1000.0, 2)
                        assembled_parts.append(safe_piece)
                        yield StreamEvent(kind="delta", content=safe_piece)

                tail = redactor.flush()
                if tail:
                    if ttft_ms is None:
                        ttft_ms = round((time.perf_counter() - started) * 1000.0, 2)
                    assembled_parts.append(tail)
                    yield StreamEvent(kind="delta", content=tail)

                breaker.record_success()
                full_text = "".join(assembled_parts)
                completion_tokens = estimate_tokens(full_text)
                total_ms = round((time.perf_counter() - started) * 1000.0, 2)
                ttft_final = ttft_ms if ttft_ms is not None else total_ms
                cost = round(self._estimate_cost(provider, prompt_tokens, completion_tokens), 6)

                output_events = [f"output_redacted:{r}" for r in redactor.findings]
                if redactor.findings:
                    self.telemetry.record_guardrail_redactions(redactor.findings)
                all_events = input_guardrail_events + output_events

                if use_cache and full_text:
                    self.cache.set(
                        cache_key,
                        CacheEntry(
                            response_text=full_text,
                            provider=name,
                            model=provider.spec.model,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            created_at=time.monotonic(),
                        ),
                    )

                span = TraceSpan(
                    trace_id=trace_id,
                    span_id=span_id,
                    timestamp_unix=time.time(),
                    endpoint=endpoint,
                    provider=name,
                    model=provider.spec.model,
                    status="ok",
                    cache_hit=False,
                    failover_attempts=failover_attempts,
                    ttft_ms=ttft_final,
                    total_latency_ms=total_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    estimated_cost_usd=cost,
                    guardrail_events=all_events,
                )
                self.telemetry.record_span(span)
                yield StreamEvent(
                    kind="done",
                    metadata={
                        "trace_id": trace_id,
                        "provider": name,
                        "model": provider.spec.model,
                        "cache_hit": False,
                        "failover_attempts": failover_attempts,
                        "ttft_ms": ttft_final,
                        "total_latency_ms": total_ms,
                        "estimated_cost_usd": cost,
                        "guardrail_events": all_events,
                    },
                )
                return
            except ProviderError as exc:
                breaker.record_failure()
                last_error = str(exc)
                if idx < len(candidates) - 1:
                    failover_attempts += 1
                continue

        total_ms = round((time.perf_counter() - started) * 1000.0, 2)
        self.telemetry.record_span(
            TraceSpan(
                trace_id=trace_id,
                span_id=span_id,
                timestamp_unix=time.time(),
                endpoint=endpoint,
                provider="none",
                model=model or "auto",
                status="error",
                cache_hit=False,
                failover_attempts=failover_attempts,
                ttft_ms=total_ms,
                total_latency_ms=total_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
                estimated_cost_usd=0.0,
                guardrail_events=input_guardrail_events,
                error=last_error,
            )
        )
        raise GatewayError(503, "all_providers_unavailable", last_error)
