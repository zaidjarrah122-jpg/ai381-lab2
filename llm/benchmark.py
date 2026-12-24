"""Benchmark an OpenAI-compatible LLM endpoint.

Measures, at concurrency 1 and 4 (streaming requests):
    TTFT      time to first token (seconds, median)
    tok/s     generated tokens per second for ONE request (median)
    total     tokens per second for ALL parallel requests together (throughput)
and, with --cost-per-hour, the cost per million generated tokens:
    cost per 1M tokens = price per hour / (throughput tokens per second x 3600) x 1,000,000

    python -m llm.benchmark                                     # laptop, through the gateway
    python -m llm.benchmark --base-url http://localhost:8003/v1 --model qwen2.5:3b --cost-per-hour 0.216
"""
import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from llm import settings

PROMPTS = [
    "Explain in three sentences why customers cancel internet subscriptions.",
    "Write three short tips to keep a customer happy.",
    "Describe what a churn prediction model does in three sentences.",
    "Give three reasons to choose a fiber internet plan.",
]


def one_request(base_url: str, model: str, prompt: str, max_tokens: int) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.0, "stream": True,
            "stream_options": {"include_usage": True}}
    start = time.perf_counter()
    ttft, chunks, usage = None, 0, None
    with httpx.stream("POST", f"{base_url}/chat/completions", json=body, timeout=900) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            choices = chunk.get("choices") or []
            if choices and choices[0].get("delta", {}).get("content"):
                chunks += 1
                if ttft is None:
                    ttft = time.perf_counter() - start
            if chunk.get("usage"):
                usage = chunk["usage"]
    total = time.perf_counter() - start
    tokens = int((usage or {}).get("completion_tokens") or chunks)
    ttft = ttft if ttft is not None else total
    gen_time = max(total - ttft, 1e-6)
    return {"ttft": ttft, "total": total, "tokens": tokens, "tok_s": tokens / gen_time}


def run_level(base_url: str, model: str, concurrency: int, rounds: int, max_tokens: int) -> dict:
    results, wall = [], 0.0
    for _ in range(rounds):
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(one_request, base_url, model, PROMPTS[i % len(PROMPTS)], max_tokens)
                       for i in range(concurrency)]
            results += [f.result() for f in futures]
        wall += time.perf_counter() - start
    return {
        "concurrency": concurrency,
        "requests": len(results),
        "ttft_s": statistics.median(r["ttft"] for r in results),
        "tok_s_per_request": statistics.median(r["tok_s"] for r in results),
        "throughput_tok_s": sum(r["tokens"] for r in results) / wall,
    }


def cost_per_million(cost_per_hour: float, tokens_per_second: float) -> float:
    return cost_per_hour / (tokens_per_second * 3600) * 1_000_000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default=settings.LLM_BASE_URL)
    parser.add_argument("--model", default=settings.LLM_MODEL)
    parser.add_argument("--cost-per-hour", type=float, default=None, help="e.g. 0.216 (Azure Container Apps 2 vCPU/4 GiB)")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()

    print(f"Benchmark: {args.model} at {args.base_url}")
    print("Warm-up request (loads the model)...", flush=True)
    one_request(args.base_url, args.model, "Say hello.", 8)

    rows = [run_level(args.base_url, args.model, c, args.rounds, args.max_tokens) for c in (1, 4)]

    header = "| concurrency | requests | TTFT (s) | tok/s per request | total tok/s |"
    if args.cost_per_hour:
        header += " cost per 1M tokens (USD) |"
    print()
    print(header)
    print("|" + "---|" * (header.count("|") - 1))
    for row in rows:
        line = (f"| {row['concurrency']} | {row['requests']} | {row['ttft_s']:.2f} | "
                f"{row['tok_s_per_request']:.1f} | {row['throughput_tok_s']:.1f} |")
        if args.cost_per_hour:
            line += f" {cost_per_million(args.cost_per_hour, row['throughput_tok_s']):.2f} |"
        print(line)
    if args.cost_per_hour:
        print(f"\ncost per 1M tokens = {args.cost_per_hour} USD/h / (total tok/s x 3600) x 1,000,000")


if __name__ == "__main__":
    main()
