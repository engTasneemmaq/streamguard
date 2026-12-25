from __future__ import annotations

from streamguard.circuit_breaker import BreakerState, CircuitBreaker
from streamguard.rate_limiter import TokenBucketLimiter


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_circuit_breaker_lifecycle_closed_open_half_open_closed() -> None:
    clock = FakeClock()
    cb = CircuitBreaker("primary", failure_threshold=2, recovery_timeout_s=10.0, clock=clock)

    assert cb.state == BreakerState.CLOSED
    assert cb.allow_request() is True
    cb.record_failure()
    assert cb.state == BreakerState.CLOSED

    cb.record_failure()
    assert cb.state == BreakerState.OPEN
    assert cb.allow_request() is False

    clock.advance(5.0)
    assert cb.state == BreakerState.OPEN
    assert cb.snapshot().retry_after_s == 5.0

    clock.advance(5.1)
    assert cb.state == BreakerState.HALF_OPEN
    # Only one probe request should pass while half-open
    assert cb.allow_request() is True
    assert cb.allow_request() is False

    cb.record_success()
    assert cb.state == BreakerState.CLOSED
    assert cb.snapshot().consecutive_failures == 0


def test_half_open_failure_reopens_circuit() -> None:
    clock = FakeClock()
    cb = CircuitBreaker("primary", failure_threshold=1, recovery_timeout_s=5.0, clock=clock)

    cb.record_failure()
    assert cb.state == BreakerState.OPEN
    clock.advance(5.5)
    assert cb.allow_request() is True
    cb.record_failure()
    assert cb.state == BreakerState.OPEN
    assert cb.snapshot().opened_count == 2


def test_token_bucket_burst_and_refill() -> None:
    clock = FakeClock()
    limiter = TokenBucketLimiter(rate_per_sec=2.0, burst=2, clock=clock)

    assert limiter.allow("tenant-a") == (True, 0.0)
    assert limiter.allow("tenant-a") == (True, 0.0)
    allowed, retry = limiter.allow("tenant-a")
    assert allowed is False
    assert retry > 0.0

    # Independent tenant still allowed
    assert limiter.allow("tenant-b") == (True, 0.0)

    # After 0.5s at 2 rps -> 1 token refilled
    clock.advance(0.5)
    assert limiter.allow("tenant-a") == (True, 0.0)
