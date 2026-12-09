"""Run the multi-step scenarios (harness/scenarios.json) against any system through the same interface.

    python -m harness.scenarios --system B2            # all scenarios
    python -m harness.scenarios --system B0 --only S5-retry-cancel

Writes results/scenarios/<timestamp>_<system>.json with every step's input, output and checks.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict
from datetime import datetime, timedelta, timezone

from eval.common import normalize
from harness import agent
from harness.run import collect_meta, preflight
from memsvc.backends import SYSTEMS, make_backend
from memsvc.config import ROOT, load_config
from memsvc.embedder import Embedder
from memsvc.errors import ServiceError
from memsvc.faults import FaultInjector
from memsvc.llm import LLMClient

SCENARIOS = ROOT / "harness" / "scenarios.json"


def _fill(text: str, answers: dict) -> str:
    def sub(m):
        facts = answers.get(m.group(1), {}).get("facts", [])
        return facts[0]["value"] if facts else "<нет ответа>"
    return re.sub(r"\$\{answer:([\w-]+)\}", sub, text)


def _has(blob: str, value: str) -> bool:
    return normalize(value) in normalize(blob)


def check_step(expect: dict, out: dict, event_ids: set[str]) -> dict:
    checks = {}
    if "status" in expect:
        checks["status"] = out["status"] == expect["status"]
    if "server_status" in expect:
        checks["server_status"] = out.get("server_status") == expect["server_status"]
    kinds = {w.get("kind") for w in out.get("warnings", [])}
    if "warning_kinds" in expect:
        checks["warning_kinds"] = set(expect["warning_kinds"]) <= kinds
    ctx = out.get("context", "")
    for x in expect.get("context_contains", []):
        checks[f"context_contains:{x}"] = (f"[{x} |" in ctx) if x in event_ids else _has(ctx, x)
    for x in expect.get("context_excludes", []):
        checks[f"context_excludes:{x}"] = not _has(ctx, x)
    for x, n in expect.get("context_count", {}).items():
        checks[f"context_count:{x}"] = ctx.count(f"[{x} |") == n
    for k in ("stop_reason", "truncated"):
        if k in expect:
            checks[k] = out.get(k) == expect[k]
    ans = out.get("answer")
    if ans is not None:
        values = [f.get("value", "") for f in ans.get("facts", [])]
        blob = " ".join(values + [ans.get("answer_text", "")])
        if "answer_status" in expect:
            checks["answer_status"] = ans.get("status") == expect["answer_status"]
        for v in expect.get("answer_values", []):
            checks[f"answer_value:{v}"] = any(_has(x, v) for x in values)
        for v in expect.get("answer_not_values", []):
            checks[f"answer_not_value:{v}"] = not any(_has(x, v) for x in values)
        for v in expect.get("answer_excludes", []):
            checks[f"answer_excludes:{v}"] = not _has(blob, v)
        if "answer_conflict_sources" in expect:
            checks["answer_conflict_sources"] = set(expect["answer_conflict_sources"]) <= set(
                ans.get("conflict_source_ids", []))
    elif any(k.startswith("answer_") for k in expect):
        checks["answer_missing"] = False
    return checks


def run_scenario(sc: dict, system: str, cfg: dict, embedder, answer_llm: LLMClient) -> dict:
    faults = FaultInjector()
    backend = make_backend(system, cfg, embedder, faults)
    answers, steps, delivered, event_ids = {}, [], 0, set()

    def make_event(step: dict, op: str, *, event_id=None, at=None, text=None, expires_at=None) -> dict:
        nonlocal delivered
        delivered += 1
        ev = {"delivery_id": f"d{delivered}", "id": event_id or step.get("event_id") or step["id"], "op": op,
              "at": at or step["at"], "channel": step.get("channel", "user"), "scope": dict(sc["scope"]),
              "text": _fill(text or step["text"], answers)}
        if expires_at or step.get("expires_at"):
            ev["expires_at"] = expires_at or step["expires_at"]
        event_ids.add(ev["id"])
        return ev

    t_start = time.monotonic()
    for step in sc["steps"]:
        rec = {"id": step["id"], "do": step["do"]}
        if step["do"] == "faults":
            faults.rules = list(step["rules"])
            rec["rules"] = step["rules"]
            steps.append(rec)
            continue
        if step["do"] in ("ingest", "forget"):
            ev = make_event(step, step["do"])
            res = asdict(backend.submit(ev))
            try:  # the service finished; a "transport" fault loses its response on the way to the client
                faults.check("transport", "response")
            except ServiceError as err:
                res = {**res, "server_status": res["status"], "status": err.code, "warnings": []}
            rec.update({"input": ev, "output": res, "checks": check_step(step.get("expect", {}), res, event_ids)})
        elif step["do"] == "bulk_ingest":
            base = datetime.fromisoformat(step["at"].replace("Z", "+00:00"))
            outs = []
            for i in range(1, step["count"] + 1):
                at = (base + timedelta(minutes=step.get("step_minutes", 1) * i)).strftime("%Y-%m-%dT%H:%M:%SZ")
                ev = make_event(step, "ingest", event_id=f"{step['id']}-{i}", at=at,
                                text=step["text"].replace("{i}", str(i)))
                outs.append(asdict(backend.submit(ev)))
            statuses = sorted({o["status"] for o in outs})
            rec.update({"count": len(outs), "statuses": statuses,
                        "latency_s_total": round(sum(o["latency_s"] for o in outs), 3),
                        "checks": {"all_status": statuses == [step["expect"]["status"]]}})
        elif step["do"] == "recall":
            q = {"scope": dict(sc["scope"]), "now": step["now"], "text": step["text"],
                 "token_budget": step.get("token_budget", 2048)}
            res = asdict(backend.recall(q))
            if step.get("answer") and res["status"] == "ok":
                res["answer"] = agent.answer(answer_llm, q["text"], q["now"], res["context"],
                                             cfg["llm"]["max_tokens_answer"], cfg["answer_instructions"])
                answers[step["id"]] = res["answer"]
            rec.update({"input": q, "output": res, "checks": check_step(step.get("expect", {}), res, event_ids)})
        rec["passed"] = all(rec["checks"].values())
        rec["fired_faults"] = list(faults.fired)
        faults.fired.clear()
        steps.append(rec)
    backend.close()
    checked = [s for s in steps if "checks" in s]
    return {"id": sc["id"], "title": sc["title"], "covers": sc["covers"],
            "passed": all(s["passed"] for s in checked), "steps_passed": sum(s["passed"] for s in checked),
            "steps_checked": len(checked), "wall_s": round(time.monotonic() - t_start, 2), "steps": steps}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--system", required=True, choices=SYSTEMS)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--config", default=str(ROOT / "configs" / "kt3_run.json"))
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    spec = json.loads(SCENARIOS.read_text(encoding="utf-8"))
    embedder = Embedder(cfg["embedder"]) if args.system != "B0" else None
    answer_llm = LLMClient(cfg["llm"])
    meta_args = argparse.Namespace(system=args.system, split="scenarios", rep=1, workers=1, limit=None, ids=args.only)
    meta = collect_meta(cfg, meta_args, "harness/scenarios.json")
    preflight(cfg, meta)
    results = []
    for sc in spec["scenarios"]:
        if args.only and sc["id"] not in args.only:
            continue
        r = run_scenario(sc, args.system, cfg, embedder, answer_llm)
        results.append(r)
        print(f"{r['id']:<24} {'PASS' if r['passed'] else 'FAIL'}  {r['steps_passed']}/{r['steps_checked']} steps"
              f"  {r['wall_s']}s", flush=True)
        for s in r["steps"]:
            bad = [k for k, v in s.get("checks", {}).items() if not v]
            if bad:
                got = s.get("output", {}).get("status") or s.get("statuses")
                ans = s.get("output", {}).get("answer", {})
                print(f"    {s['id']}: failed {bad} (status={got}, answer={ans.get('status')} "
                      f"{[f.get('value') for f in ans.get('facts', [])]})")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "results" / "scenarios" / f"{stamp}_{args.system}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": meta, "spec_version": spec["version"], "results": results},
                              ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{sum(r['passed'] for r in results)}/{len(results)} scenarios passed -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
