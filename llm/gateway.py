"""A small LLM gateway with an OpenAI-compatible API (port 8001).

Every request goes:  your code -> gateway :8001 -> Ollama :11434
The gateway forwards the request and publishes, on /metrics, the same numbers
whatever model runs behind it:
    llm_requests_total{model,status}
    llm_prompt_tokens_total{model}, llm_generation_tokens_total{model}
    llm_request_latency_seconds{model}        (histogram)
    llm_time_to_first_token_seconds{model}    (histogram, streaming requests)

    uvicorn llm.gateway:app --port 8001      (docker compose starts it for you)
"""
import json
import os
import time

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

UPSTREAM = os.environ.get("UPSTREAM_URL", "http://localhost:11434/v1").rstrip("/")
TIMEOUT = float(os.environ.get("UPSTREAM_TIMEOUT", "600"))

REQUESTS = Counter("llm_requests_total", "LLM requests through the gateway.", ["model", "status"])
PROMPT_TOKENS = Counter("llm_prompt_tokens_total", "Prompt (input) tokens.", ["model"])
GENERATION_TOKENS = Counter("llm_generation_tokens_total", "Generated (output) tokens.", ["model"])
_BUCKETS = (0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 13, 20, 30, 60, 120, 300)
LATENCY = Histogram("llm_request_latency_seconds", "Full request latency.", ["model"], buckets=_BUCKETS)
TTFT = Histogram("llm_time_to_first_token_seconds", "Time to first token.", ["model"], buckets=_BUCKETS)

app = FastAPI(title="AI381 Lab 6 LLM gateway")


def record_usage(model: str, usage: dict | None) -> None:
    usage = usage or {}
    PROMPT_TOKENS.labels(model).inc(int(usage.get("prompt_tokens", 0) or 0))
    GENERATION_TOKENS.labels(model).inc(int(usage.get("completion_tokens", 0) or 0))


@app.get("/health")
def health():
    return {"status": "ok", "upstream": UPSTREAM}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/v1/models")
async def models():
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.get(f"{UPSTREAM}/models")
    return JSONResponse(r.json(), status_code=r.status_code)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    model = str(body.get("model", "unknown"))
    start = time.perf_counter()

    if not body.get("stream"):
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT) as client:
                r = await client.post(f"{UPSTREAM}/chat/completions", json=body)
        except httpx.HTTPError as exc:
            REQUESTS.labels(model, "error").inc()
            return JSONResponse({"error": f"upstream unavailable: {exc}"}, status_code=502)
        elapsed = time.perf_counter() - start
        LATENCY.labels(model).observe(elapsed)
        TTFT.labels(model).observe(elapsed)   # non-streaming: first token arrives with the answer
        REQUESTS.labels(model, str(r.status_code)).inc()
        data = r.json()
        if r.status_code == 200:
            record_usage(model, data.get("usage"))
        return JSONResponse(data, status_code=r.status_code)

    # streaming: ask the server to send the token usage in the last chunk
    body.setdefault("stream_options", {"include_usage": True})

    async def stream():
        first, status, usage, chunks = True, "200", None, 0
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT) as client:
                async with client.stream("POST", f"{UPSTREAM}/chat/completions", json=body) as r:
                    status = str(r.status_code)
                    async for line in r.aiter_lines():
                        if not line:
                            continue
                        if line.startswith("data: ") and line != "data: [DONE]":
                            try:
                                chunk = json.loads(line[6:])
                            except json.JSONDecodeError:
                                chunk = {}
                            delta = (chunk.get("choices") or [{}])[0].get("delta", {}) if chunk.get("choices") else {}
                            if delta.get("content"):
                                chunks += 1
                                if first:
                                    TTFT.labels(model).observe(time.perf_counter() - start)
                                    first = False
                            if chunk.get("usage"):
                                usage = chunk["usage"]
                        yield line + "\n\n"
        except httpx.HTTPError:
            status = "error"
        finally:
            LATENCY.labels(model).observe(time.perf_counter() - start)
            REQUESTS.labels(model, status).inc()
            record_usage(model, usage or {"completion_tokens": chunks})

    return StreamingResponse(stream(), media_type="text/event-stream")
