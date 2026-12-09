"""Load test of the local LLM server on the project's real prompt shape (answer-agent requests).

    python -m serving.bench --concurrency 1 4 8 16 32 --requests 48

For each concurrency level it sends N streaming requests, keeping C in flight, and records per request:
TTFT (time to first token), ITL (mean inter-token latency), e2e latency, output tokens. Reports P50/P95
and aggregate throughput. Results go to results/bench/<timestamp>.json — they feed design_doc §3 (budgets
recomputed from measurements). Prompts come from the visible split with B0 contexts, so lengths are realistic.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from datetime import datetime, timezone

import httpx
from openai import AsyncOpenAI

from eval.common import read_jsonl, system_input
from harness.agent import build_messages
from memsvc.backends.b0_log import LogSuffixBackend
from memsvc.config import ROOT, llm_api_key, load_config


def realistic_prompts(n: int) -> list[list[dict]]:
    prompts = []
    for case in read_jsonl(ROOT / "eval/visible.jsonl"):
        inp = system_input(case)
        b0 = LogSuffixBackend()
        for ev in inp["events"]:
            b0.submit(ev)
        q = inp["queries"][-1]["input"]
        prompts.append(build_messages(q["text"], q["now"], b0.recall(q).context))
        if len(prompts) >= n:
            break
    return prompts


def pct(values: list[float], p: float):
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 4)


async def one_request(client: AsyncOpenAI, model: str, messages: list[dict], max_tokens: int) -> dict:
    t0 = time.perf_counter()
    first = None
    stamps = []
    usage = None
    stream = await client.chat.completions.create(model=model, messages=messages, max_tokens=max_tokens,
                                                  temperature=0.0, seed=2439, stream=True,
                                                  stream_options={"include_usage": True})
    async for chunk in stream:
        now = time.perf_counter()
        if chunk.choices and chunk.choices[0].delta.content:
            if first is None:
                first = now
            stamps.append(now)
        if chunk.usage:
            usage = chunk.usage
    end = time.perf_counter()
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    return {"ttft_s": (first or end) - t0, "e2e_s": end - t0, "itl_s": statistics.mean(gaps) if gaps else None,
            "prompt_tokens": usage.prompt_tokens if usage else None,
            "output_tokens": usage.completion_tokens if usage else len(stamps)}


async def level(client, model, prompts, concurrency: int, n: int, max_tokens: int) -> dict:
    sem = asyncio.Semaphore(concurrency)

    async def guarded(i):
        async with sem:
            return await one_request(client, model, prompts[i % len(prompts)], max_tokens)

    t0 = time.perf_counter()
    results = await asyncio.gather(*(guarded(i) for i in range(n)))
    wall = time.perf_counter() - t0
    out_tokens = sum(r["output_tokens"] or 0 for r in results)
    in_tokens = sum(r["prompt_tokens"] or 0 for r in results)
    return {
        "concurrency": concurrency, "requests": n, "wall_s": round(wall, 3),
        "throughput_req_s": round(n / wall, 3), "output_tok_s": round(out_tokens / wall, 1),
        "prompt_tok_s": round(in_tokens / wall, 1),
        "ttft_p50_s": pct([r["ttft_s"] for r in results], 0.5), "ttft_p95_s": pct([r["ttft_s"] for r in results], 0.95),
        "e2e_p50_s": pct([r["e2e_s"] for r in results], 0.5), "e2e_p95_s": pct([r["e2e_s"] for r in results], 0.95),
        "itl_p50_ms": round(1000 * pct([r["itl_s"] for r in results if r["itl_s"]], 0.5), 2),
        "mean_prompt_tokens": round(in_tokens / n, 1), "mean_output_tokens": round(out_tokens / n, 1),
    }


async def main_async(args) -> dict:
    cfg = load_config(args.config)
    llm = cfg["llm"]
    client = AsyncOpenAI(base_url=llm["base_url"], api_key=llm_api_key(), timeout=120, max_retries=0)
    prompts = realistic_prompts(64)
    await one_request(client, llm["served_model_name"], prompts[0], 16)  # warm-up
    levels = []
    for c in args.concurrency:
        res = await level(client, llm["served_model_name"], prompts, c, max(args.requests, c), args.max_tokens)
        levels.append(res)
        print(json.dumps(res, ensure_ascii=False), flush=True)
    base = llm["base_url"].rsplit("/v1", 1)[0]
    async with httpx.AsyncClient() as h:
        version = (await h.get(f"{base}/version")).json().get("version")
    return {"started_at": datetime.now(timezone.utc).isoformat(), "model": llm["model"], "vllm": version,
            "max_tokens": args.max_tokens, "levels": levels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "kt3_run.json"))
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    ap.add_argument("--requests", type=int, default=48)
    ap.add_argument("--max-tokens", type=int, default=128)
    args = ap.parse_args()
    report = asyncio.run(main_async(args))
    out = ROOT / "results" / "bench" / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_llm_bench.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
