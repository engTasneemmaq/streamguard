from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable


class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class BreakerSnapshot:
    name: str
    state: str
    consecutive_failures: int
    total_failures: int
    total_successes: int
    opened_count: int
    retry_after_s: float


class CircuitBreaker:
    """Three-state circuit breaker protecting upstream model providers."""

    def __init__(
        self,
        name: str,
        failure_threshold: int = 3,
        recovery_timeout_s: float = 15.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if recovery_timeout_s <= 0:
            raise ValueError("recovery_timeout_s must be > 0")
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self._clock = clock

        self._state = BreakerState.CLOSED
        self._consecutive_failures = 0
        self._total_failures = 0
        self._total_successes = 0
        self._opened_count = 0
        self._opened_at: float | None = None
        self._half_open_probe_active = False

    @property
    def state(self) -> BreakerState:
        if self._state == BreakerState.OPEN and self._opened_at is not None:
            if (self._clock() - self._opened_at) >= self.recovery_timeout_s:
                self._state = BreakerState.HALF_OPEN
                self._half_open_probe_active = False
        return self._state

    def allow_request(self) -> bool:
        current = self.state
        if current == BreakerState.CLOSED:
            return True
        if current == BreakerState.OPEN:
            return False
        if not self._half_open_probe_active:
            self._half_open_probe_active = True
            return True
        return False

    def record_success(self) -> None:
        self._total_successes += 1
        self._consecutive_failures = 0
        self._opened_at = None
        self._half_open_probe_active = False
        self._state = BreakerState.CLOSED

    def record_failure(self) -> None:
        self._total_failures += 1
        self._consecutive_failures += 1
        current = self.state
        should_open = (
            current == BreakerState.HALF_OPEN
            or self._consecutive_failures >= self.failure_threshold
        )
        if should_open:
            self._state = BreakerState.OPEN
            self._opened_at = self._clock()
            self._opened_count += 1
            self._half_open_probe_active = False

    def reset(self) -> None:
        self._state = BreakerState.CLOSED
        self._consecutive_failures = 0
        self._opened_at = None
        self._half_open_probe_active = False

    def snapshot(self) -> BreakerSnapshot:
        current = self.state
        retry_after = 0.0
        if current == BreakerState.OPEN and self._opened_at is not None:
            retry_after = max(0.0, self.recovery_timeout_s - (self._clock() - self._opened_at))
        return BreakerSnapshot(
            name=self.name,
            state=current.value,
            consecutive_failures=self._consecutive_failures,
            total_failures=self._total_failures,
            total_successes=self._total_successes,
            opened_count=self._opened_count,
            retry_after_s=round(retry_after, 3),
        )
