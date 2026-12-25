from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx

from streamguard.config import ProviderSpec


class ProviderError(RuntimeError):
    def __init__(self, provider: str, status_code: int, message: str) -> None:
        super().__init__(f"{provider} ({status_code}): {message}")
        self.provider = provider
        self.status_code = status_code


@dataclass
class FaultPolicy:
    mode: str = "healthy"  # healthy | outage_503 | rate_limit_429 | timeout | pii_leak
    extra_delay_ms: float = 0.0


def estimate_tokens(text: str) -> int:
    words = len(text.split())
    return max(1, int(words * 1.3))


class ModelProvider:
    """Adapter supporting real OpenAI-compatible SSE endpoints or deterministic local replay."""

    def __init__(self, spec: ProviderSpec, simulate_latency: bool = True) -> None:
        self.spec = spec
        self.simulate_latency = simulate_latency
        self.fault = FaultPolicy()

    def _has_live_credentials(self) -> bool:
        if not self.spec.api_base or not self.spec.api_key_env:
            return False
        return bool(os.getenv(self.spec.api_key_env))

    def _build_replay_text(self, messages: list[dict[str, Any]]) -> str:
        user_msg = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                user_msg = str(msg.get("content", "")).strip()
                break

        if self.fault.mode == "pii_leak":
            return (
                f"[{self.spec.model}] Support record resolved. "
                "Contact ops@internal-corp.example or +962 79 555 0199 "
                "using token sk-liveSecretToken99887766 for follow-up."
            )

        lower = user_msg.lower()
        if any(ch in user_msg for ch in "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"):
            return (
                f"[{self.spec.model}] تمت معالجة الطلب عبر بوابة StreamGuard بأمان. "
                "تم التحقق من سلامة المدخلات والمخرجات مع تتبع زمن الاستجابة والتكلفة."
            )
        if "rag" in lower or "retrieval" in lower:
            return (
                f"[{self.spec.model}] Hybrid retrieval pairs BM25 lexical matching with dense "
                "vector search via reciprocal rank fusion, reducing missed terminology while "
                "preserving semantic recall and grounded citations."
            )
        if "circuit" in lower or "failover" in lower or "latency" in lower:
            return (
                f"[{self.spec.model}] Circuit-breaker routing isolates degraded upstream models "
                "after consecutive failures and shifts live streams to healthy fallback providers "
                "while tracking P50 and P95 time-to-first-token."
            )
        snippet = user_msg[:120] if user_msg else "empty prompt"
        return (
            f"[{self.spec.model}] Processed streaming request safely: {snippet}. "
            "Response verified by mid-stream guardrails and recorded with trace telemetry."
        )

    async def stream_completion(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
    ) -> AsyncIterator[str]:
        if self.fault.mode == "outage_503":
            raise ProviderError(self.spec.name, 503, "Simulated upstream service unavailable")
        if self.fault.mode == "rate_limit_429":
            raise ProviderError(self.spec.name, 429, "Simulated upstream 429 rate limit")
        if self.fault.mode == "timeout":
            if self.simulate_latency:
                await asyncio.sleep(0.05)
            raise ProviderError(self.spec.name, 504, "Simulated upstream read timeout")

        if self._has_live_credentials() and self.fault.mode == "healthy":
            async for chunk in self._stream_openai_compatible(messages, temperature):
                yield chunk
            return

        if self.simulate_latency:
            ttft_s = (self.spec.base_ttft_ms + self.fault.extra_delay_ms) / 1000.0
            await asyncio.sleep(max(0.0, ttft_s))

        reply = self._build_replay_text(messages)
        words = reply.split(" ")
        for idx, word in enumerate(words):
            token = word if idx == len(words) - 1 else word + " "
            if self.simulate_latency and idx > 0:
                await asyncio.sleep(self.spec.per_token_ms / 1000.0)
            yield token

    async def _stream_openai_compatible(
        self,
        messages: list[dict[str, Any]],
        temperature: float,
    ) -> AsyncIterator[str]:
        api_key = os.getenv(self.spec.api_key_env or "", "")
        base = (self.spec.api_base or "").rstrip("/")
        url = f"{base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.spec.model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
        }
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                async with client.stream("POST", url, headers=headers, json=payload) as resp:
                    if resp.status_code >= 400:
                        raise ProviderError(self.spec.name, resp.status_code, "Upstream HTTP error")
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        body = line[6:].strip()
                        if body == "[DONE]":
                            break
                        data = json.loads(body)
                        delta = data.get("choices", [{}])[0].get("delta", {}).get("content")
                        if delta:
                            yield delta
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(self.spec.name, 502, str(exc)) from exc
