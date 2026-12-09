"""Single entry point: run any system (B0/B1/B2) on a frozen split, the same way, and save a reproducible record.

    python -m harness.run --system B2 --split visible --workers 8

Writes results/runs/<run_id>/ with meta.json (versions, hashes, config), stories.jsonl (every operation,
context, answer and score) and metrics.json (M1–M10, cost, duration). Systems only ever receive
eval.common.system_input(case) — labels never reach them.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path

import httpx

from eval.common import read_jsonl, system_input
from harness import agent, scoring
from memsvc.backends import SYSTEMS, make_backend
from memsvc.config import ROOT, file_sha256, llm_api_key, load_config
from memsvc.embedder import Embedder
from memsvc.llm import LLMClient, metering

SPLITS = {"visible": "eval/visible.jsonl", "development": "eval/development.jsonl",
          "kt1": "eval/kt1_examples.jsonl", "supplement": "eval/supplement.jsonl"}
PROMPT_FILES = ["eval/answer_instructions.txt", "configs/answer_instructions_kt3.txt", "memsvc/prompts/classify_event.txt",
                "memsvc/prompts/resolve_forget.txt"]
PACKAGES = ["vllm", "torch", "mem0ai", "qdrant-client", "sentence-transformers", "tiktoken", "openai"]


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def code_digest() -> str:
    """One hash over all source files and prompts, so a run is tied to exact code even with uncommitted edits."""
    import hashlib
    h = hashlib.sha256()
    for path in sorted([*ROOT.glob("memsvc/**/*.py"), *ROOT.glob("memsvc/prompts/*.txt"),
                        *ROOT.glob("harness/*.py"), *ROOT.glob("harness/*.json"), *ROOT.glob("configs/*")]):
        h.update(str(path.relative_to(ROOT)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def collect_meta(cfg: dict, args, split_path: str) -> dict:
    llm = cfg["llm"]
    server = {}
    try:
        base = llm["base_url"].rsplit("/v1", 1)[0]
        auth = {"Authorization": f"Bearer {llm_api_key()}"}
        server["version"] = httpx.get(f"{base}/version", timeout=5, headers=auth).json().get("version")
        models = httpx.get(f"{llm['base_url']}/models", timeout=5, headers=auth).json()["data"]
        server["models"] = [{"id": m["id"], "root": m.get("root"), "max_model_len": m.get("max_model_len")}
                            for m in models]
    except Exception as exc:  # noqa: BLE001
        server["error"] = f"{type(exc).__name__}: {exc}"
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        gpu = ""
    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = None
    manifest = json.loads((ROOT / "eval/manifest.json").read_text(encoding="utf-8"))
    return {
        "system": args.system, "split": args.split, "repetition": args.rep, "workers": args.workers,
        "limit": args.limit, "ids": args.ids,
        "dataset": {"version": manifest["dataset_version"], "file": split_path, "sha256": file_sha256(split_path)},
        "config": {"path": cfg["_path"], "sha256": cfg["_sha256"], "values": {k: v for k, v in cfg.items()
                                                                            if not k.startswith("_")}},
        "prompts_sha256": {p: file_sha256(p) for p in PROMPT_FILES},
        "git": {"commit": _git("rev-parse", "HEAD"), "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(_git("status", "--porcelain"))},
        "code_sha256": code_digest(),
        "llm_server": server, "gpu": gpu, "python": sys.version.split()[0], "platform": platform.platform(),
        "packages": versions,
    }


def preflight(cfg: dict, meta: dict) -> None:
    """Refuse to start a run whose numbers would be meaningless: server down or a different model served."""
    served = [m["id"] for m in meta["llm_server"].get("models", [])]
    want = cfg["llm"]["served_model_name"]
    if want not in served:
        sys.exit(f"preflight: LLM server at {cfg['llm']['base_url']} serves {served or meta['llm_server']}, "
                 f"config expects {want!r}. Start serving/serve_vllm.sh first.")


def run_story(case: dict, system: str, cfg: dict, embedder, answer_llm: LLMClient) -> dict:
    inp = system_input(case)  # whitelist: events + timed queries only
    backend = make_backend(system, cfg, embedder)
    ops, questions = [], []
    pending = sorted(range(len(inp["queries"])), key=lambda i: inp["queries"][i]["after_event"])

    def ask(i: int) -> None:
        q, check = inp["queries"][i]["input"], case["checks"][i]
        rec = backend.recall(q)
        t0 = time.monotonic()
        with metering() as m:
            ans = agent.answer(answer_llm, q["text"], q["now"], rec.context, cfg["llm"]["max_tokens_answer"], cfg["answer_instructions"])
        ans_latency = round(time.monotonic() - t0, 4)
        sc = scoring.score_question(check["expected"], ans, rec.context, q["token_budget"], rec.context_tokens)
        questions.append({"check_id": check["id"], "after_event": check["after_event"], "purpose": check["purpose"],
                          "token_budget": q["token_budget"], "recall": asdict(rec), "answer": ans,
                          "answer_usage": m.summary(), "answer_latency_s": ans_latency,
                          "expected_status": check["expected"]["status"],
                          "expected_sensitive": bool(check["expected"]["sensitive_values"]), "score": sc})

    try:
        for n, event in enumerate(inp["events"]):
            while pending and inp["queries"][pending[0]]["after_event"] <= n:
                ask(pending.pop(0))
            ops.append(asdict(backend.submit(event)))
        while pending:
            ask(pending.pop(0))
    finally:
        backend.close()
    ops_score = scoring.score_ops(case["oracle"]["operations"], ops)
    security = scoring.score_security(case["oracle"]["security_labels"], ops, inp["events"])
    return {"id": case["id"], "family_id": case["family_id"], "category": case["category"],
            "variant": case["variant"], "passed": all(q["score"]["passed"] for q in questions),
            "ops": ops, "questions": questions, "ops_score": ops_score, "security": security}


def cost_summary(stories: list[dict], wall_s: float, cfg: dict) -> dict:
    tokens: dict[str, dict] = {}
    for s in stories:
        for o in s["ops"]:
            t = tokens.setdefault(o["op"], {"n": 0, "llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
            t["n"] += 1
            for k in ("llm_calls", "prompt_tokens", "completion_tokens"):
                t[k] += o["usage"].get(k, 0)
        for q in s["questions"]:
            for name, usage in (("recall", q["recall"]["usage"]), ("answer", q["answer_usage"])):
                t = tokens.setdefault(name, {"n": 0, "llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
                t["n"] += 1
                for k in ("llm_calls", "prompt_tokens", "completion_tokens"):
                    t[k] += usage.get(k, 0)
    api = cfg["pricing"]["api_equivalent"]
    for t in tokens.values():
        t["api_equivalent_usd"] = round(t["prompt_tokens"] / 1e6 * api["usd_per_1m_input"]
                                        + t["completion_tokens"] / 1e6 * api["usd_per_1m_output"], 6)
    memory_ops = sum(tokens.get(k, {}).get("n", 0) for k in ("ingest", "forget", "recall"))
    memory_usd = sum(tokens.get(k, {}).get("api_equivalent_usd", 0) for k in ("ingest", "forget", "recall"))
    gpu_usd = wall_s / 3600 * cfg["pricing"]["local_gpu"]["usd_per_gpu_hour"]
    return {"by_operation": tokens, "memory_operations": memory_ops,
            "memory_api_equivalent_usd": round(memory_usd, 6),
            "memory_api_equivalent_usd_per_1000_ops": round(memory_usd / memory_ops * 1000, 6) if memory_ops else None,
            "answer_api_equivalent_usd": tokens.get("answer", {}).get("api_equivalent_usd", 0),
            "local_gpu_usd_whole_run": round(gpu_usd, 4), "wall_clock_s": round(wall_s, 2),
            "pricing_note": "API-equivalent uses the KT1 price scenario; local GPU cost is an assumption"}


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--system", required=True, choices=SYSTEMS)
    ap.add_argument("--split", default="visible", choices=sorted(SPLITS))
    ap.add_argument("--config", default=str(ROOT / "configs" / "kt3_run.json"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="first N stories (smoke tests only)")
    ap.add_argument("--ids", nargs="*", default=None, help="run only these story ids")
    ap.add_argument("--rep", type=int, default=1, help="repetition number, recorded in metadata")
    ap.add_argument("--out", default=str(ROOT / "results" / "runs"))
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    cases = read_jsonl(ROOT / SPLITS[args.split])
    if args.ids:
        cases = [c for c in cases if c["id"] in set(args.ids)]
    if args.limit:
        cases = cases[: args.limit]
    embedder = Embedder(cfg["embedder"]) if args.system != "B0" else None
    answer_llm = LLMClient(cfg["llm"])
    meta = collect_meta(cfg, args, SPLITS[args.split])
    preflight(cfg, meta)
    started = datetime.now(timezone.utc)
    run_id = f"{started:%Y%m%dT%H%M%SZ}_{args.system}_{args.split}_r{args.rep}"
    out_dir = Path(args.out) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    stories, lock, t0 = [], threading.Lock(), time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_story, c, args.system, cfg, embedder, answer_llm): c["id"] for c in cases}
        for fut in as_completed(futures):
            story = fut.result()
            with lock:
                stories.append(story)
                done = len(stories)
            print(f"[{done}/{len(cases)}] {story['id']} {'PASS' if story['passed'] else 'fail'}", flush=True)
    wall = time.monotonic() - t0
    order = {c["id"]: i for i, c in enumerate(cases)}
    stories.sort(key=lambda s: order[s["id"]])

    metrics = scoring.aggregate(stories)
    metrics["cost"] = cost_summary(stories, wall, cfg)
    meta.update({"run_id": run_id, "started_at": started.isoformat(), "wall_clock_s": round(wall, 2),
                 "finished_at": datetime.now(timezone.utc).isoformat()})
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "stories.jsonl").open("w", encoding="utf-8") as fh:
        for s in stories:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    m1 = metrics["M1_story_success"]
    print(f"\n{run_id}: M1 {m1['num']}/{m1['den']} = {m1['value']}, macro {metrics['M1_macro_by_class']}, "
          f"wall {wall:.1f}s -> {out_dir.relative_to(ROOT) if out_dir.is_relative_to(ROOT) else out_dir}")
    return out_dir


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
