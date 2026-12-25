from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class CacheEntry:
    response_text: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    created_at: float


class ResponseCache:
    """Bounded LRU + TTL response cache keyed by normalized prompt and parameters."""

    def __init__(
        self,
        max_entries: int = 512,
        ttl_s: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_entries = max(1, max_entries)
        self.ttl_s = max(1.0, ttl_s)
        self._clock = clock
        self._store: OrderedDict[str, CacheEntry] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def build_key(messages: list[dict[str, Any]], model: str | None, temperature: float) -> str:
        normalized = [
            {
                "role": str(m.get("role", "")).strip().lower(),
                "content": " ".join(str(m.get("content", "")).split()),
            }
            for m in messages
        ]
        payload = {
            "messages": normalized,
            "model": (model or "auto").strip().lower(),
            "temperature": round(float(temperature), 2),
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def get(self, key: str) -> CacheEntry | None:
        entry = self._store.get(key)
        if entry is None:
            self.misses += 1
            return None
        if (self._clock() - entry.created_at) > self.ttl_s:
            del self._store[key]
            self.misses += 1
            return None
        self._store.move_to_end(key)
        self.hits += 1
        return entry

    def set(self, key: str, entry: CacheEntry) -> None:
        self._store[key] = entry
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()

    @property
    def size(self) -> int:
        return len(self._store)
