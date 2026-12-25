from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from streamguard import __version__
from streamguard.config import GatewayConfig
from streamguard.rate_limiter import TokenBucketLimiter
from streamguard.router import GatewayError, StreamRouter


class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(system|user|assistant)$")
    content: str = Field(..., min_length=1, max_length=16000)


class ChatCompletionRequest(BaseModel):
    model: str | None = "auto"
    messages: list[ChatMessage] = Field(..., min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    stream: bool = True
    use_cache: bool = True
    preferred_provider: str | None = None


class FaultUpdateRequest(BaseModel):
    provider: str
    mode: str = Field(..., pattern="^(healthy|outage_503|rate_limit_429|timeout|pii_leak)$")
    extra_delay_ms: float = Field(default=0.0, ge=0.0, le=5000.0)


def create_app(config: GatewayConfig | None = None) -> FastAPI:
    cfg = config or GatewayConfig()
    router = StreamRouter(cfg)
    limiter = TokenBucketLimiter(rate_per_sec=cfg.rate_limit_rps, burst=cfg.rate_limit_burst)

    app = FastAPI(
        title="StreamGuard AI Gateway",
        version=__version__,
        description=(
            "Streaming LLM gateway with circuit-breaker failover, "
            "EN/AR guardrails, and observability."
        ),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.router = router
    app.state.limiter = limiter

    docs_index = Path(__file__).resolve().parent.parent / "docs" / "index.html"

    @app.get("/", include_in_schema=False)
    async def root() -> Any:
        if docs_index.exists():
            return FileResponse(docs_index)
        return {"service": "streamguard", "version": __version__, "docs": "/docs"}

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    async def readyz() -> dict[str, Any]:
        statuses = router.provider_statuses()
        healthy = [s["name"] for s in statuses if s["breaker_state"] != "open"]
        if not healthy:
            raise HTTPException(status_code=503, detail="All upstream provider circuits are open")
        return {"status": "ready", "available_providers": healthy}

    @app.get("/v1/providers")
    async def list_providers() -> dict[str, Any]:
        return {"providers": router.provider_statuses()}

    @app.post("/admin/faults")
    async def update_fault(body: FaultUpdateRequest) -> dict[str, Any]:
        try:
            router.set_fault(body.provider, body.mode, body.extra_delay_ms)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"updated": body.provider, "providers": router.provider_statuses()}

    @app.post("/admin/cache/clear")
    async def clear_cache() -> dict[str, Any]:
        router.cache.clear()
        return {"cleared": True, "size": router.cache.size}

    @app.get("/v1/telemetry")
    async def telemetry_summary() -> dict[str, Any]:
        return {
            "summary": router.telemetry.summary(),
            "cache": {
                "size": router.cache.size,
                "hits": router.cache.hits,
                "misses": router.cache.misses,
            },
            "providers": router.provider_statuses(),
            "recent_traces": router.telemetry.recent_spans(limit=20),
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    async def prometheus_metrics() -> PlainTextResponse:
        return PlainTextResponse(
            content=router.telemetry.render_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest, request: Request) -> Any:
        client_key = request.headers.get("x-api-key") or (
            request.client.host if request.client else "anonymous"
        )
        allowed, retry_after = limiter.allow(client_key)
        if not allowed:
            router.telemetry.record_rate_limit()
            raise HTTPException(
                status_code=429,
                detail={"error": "rate_limit_exceeded", "retry_after_s": retry_after},
                headers={"Retry-After": str(retry_after)},
            )

        messages = [m.model_dump() for m in req.messages]
        created = int(time.time())

        if not req.stream:
            chunks: list[str] = []
            meta: dict[str, Any] = {}
            try:
                async for event in router.stream_chat(
                    messages=messages,
                    model=req.model,
                    temperature=req.temperature,
                    use_cache=req.use_cache,
                    preferred_provider=req.preferred_provider,
                ):
                    if event.kind == "delta":
                        chunks.append(event.content)
                    elif event.kind == "done":
                        meta = event.metadata
            except GatewayError as exc:
                raise HTTPException(
                    status_code=exc.status_code,
                    detail={"error": exc.code, "message": str(exc), "rule": exc.rule},
                ) from exc

            return {
                "id": f"chatcmpl-{meta.get('trace_id', '')[:12]}",
                "object": "chat.completion",
                "created": created,
                "model": meta.get("model", req.model),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "".join(chunks)},
                        "finish_reason": "stop",
                    }
                ],
                "streamguard": meta,
            }

        async def sse_generator() -> Any:
            try:
                async for event in router.stream_chat(
                    messages=messages,
                    model=req.model,
                    temperature=req.temperature,
                    use_cache=req.use_cache,
                    preferred_provider=req.preferred_provider,
                ):
                    if event.kind == "delta":
                        frame = {
                            "object": "chat.completion.chunk",
                            "created": created,
                            "choices": [{"index": 0, "delta": {"content": event.content}}],
                        }
                        yield f"data: {json.dumps(frame, ensure_ascii=False)}\n\n"
                    elif event.kind == "done":
                        frame = {
                            "object": "chat.completion.chunk",
                            "created": created,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            "streamguard": event.metadata,
                        }
                        yield f"data: {json.dumps(frame, ensure_ascii=False)}\n\n"
                        yield "data: [DONE]\n\n"
            except GatewayError as exc:
                err = {"error": {"code": exc.code, "message": str(exc), "rule": exc.rule}}
                yield f"event: error\ndata: {json.dumps(err, ensure_ascii=False)}\n\n"

        return StreamingResponse(sse_generator(), media_type="text/event-stream")

    @app.websocket("/ws/stream")
    async def websocket_stream(ws: WebSocket) -> None:
        await ws.accept()
        try:
            while True:
                payload = await ws.receive_json()
                messages = payload.get("messages") or [
                    {"role": "user", "content": str(payload.get("prompt", ""))}
                ]
                try:
                    async for event in router.stream_chat(
                        messages=messages,
                        model=payload.get("model"),
                        temperature=float(payload.get("temperature", 0.2)),
                        use_cache=bool(payload.get("use_cache", True)),
                        preferred_provider=payload.get("preferred_provider"),
                        endpoint="/ws/stream",
                    ):
                        await ws.send_json(
                            {
                                "type": event.kind,
                                "content": event.content,
                                "metadata": event.metadata,
                            }
                        )
                except GatewayError as exc:
                    await ws.send_json(
                        {"type": "error", "code": exc.code, "message": str(exc), "rule": exc.rule}
                    )
        except WebSocketDisconnect:
            return

    return app


app = create_app()
