"""Final-submission run: every system on one vLLM server (Qwen3-8B AWQ), frozen open splits, resumable.

    uv run --frozen --extra memory python -m final.run --out "$PRIVATE_RUN" \
        --systems B0,B1,B1.1,B2-kt4,B2,oracle --splits visible,supplement --reps 1 --workers 6

Differences from kt4/run.py (the KT4 protocol is otherwise unchanged: stories, checks, scoring, answer agent):
  * config configs/final_run.json; Qwen3 tokenizer for every count; no holdout needed (it is not in this repo)
  * B2-kt4 = the KT4 B2 policies on the new generator (forget window of 60, one call per record, quoted-name
    ambiguity rule, soft delete), so the policy changes and the generator change are measured separately
  * the answering agent's whole window is budgeted: recall gets agent_window (context_limit, reserved_output,
    prompt_tokens of everything except memory, counted with the Qwen chat template) and the actual
    prompt_tokens reported by vLLM are checked against the window
  * stories run concurrently (`--workers`); latencies in these runs include queueing on one GPU and are not
    SLO measurements (those come from final/load_test.py and final/latency.py)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

from eval.common import system_input
from harness import agent, scoring
from kt4.report import dataset, sources
from kt4.run import Adapted, oracle, record
from memsvc.backends import make_backend
from memsvc.backends.b2_policy import PolicyBackend
from memsvc.backends.base import RecallResult, apply_agent_window
from memsvc.config import DEFAULT_CONFIG, ROOT, file_sha256, load_config
from memsvc.embedder import Embedder
from memsvc.errors import ServiceError
from memsvc.llm import LLMClient, metering
from memsvc.tokens import count_tokens
from memsvc.tracing import set_result, use_tracer

SYSTEMS = ("B0", "B1", "B1.1", "B2-kt4", "B2", "oracle")
VARIANTS = {"B2-nosup": {"supersession": "off"}}  # ablation: final B2 without replacement marks
KT4_B2 = {"forget_pipeline": "window", "ambiguity_rule": "quoted", "forget_mode": "exclude", "provenance_links": "off",
          "supersession": "off", "forget_derived_pass": False,
          "relevance": {"enabled": False}}


class Window:
    """Tokens of the answer prompt without memory, with the model's chat template (thinking disabled)."""

    def __init__(self, cfg: dict):
        from transformers import AutoTokenizer
        try:  # local cache first (see memsvc/embedder.py: an online check once hung a run at start-up)
            self.tok = AutoTokenizer.from_pretrained(cfg["llm"]["model"], local_files_only=True)
        except Exception:  # noqa: BLE001
            self.tok = AutoTokenizer.from_pretrained(cfg["llm"]["model"])
        self.kwargs = cfg["llm"].get("chat_template_kwargs") or {}
        self.cfg = cfg
        self._lock = threading.Lock()

    def prompt_tokens(self, question: str, now: str, context: str = "") -> int:
        msgs = agent.build_messages(question, now, context, self.cfg["answer_instructions"])
        if not context:  # build_messages renders an empty context as a placeholder; count the bare template
            msgs[-1]["content"] = msgs[-1]["content"].replace("(память пуста)", "")
        with self._lock:
            ids = self.tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **self.kwargs)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        return len(ids)


def make_system(system: str, cfg: dict, embed):
    if system == "oracle":
        return None
    if system == "B1.1":
        return Adapted(cfg, embed)
    if system == "B2-kt4" or system in VARIANTS:
        c = copy.deepcopy(cfg)
        c["b2"].update(KT4_B2 if system == "B2-kt4" else VARIANTS[system])
        return PolicyBackend(c, embed)
    return make_backend(system, cfg, embed)


def recall_for(system, backend, events_prefix, check, q):
    if backend is not None:
        return asdict(backend.recall(q))
    try:
        q = apply_agent_window(q)
    except ServiceError as exc:
        return asdict(RecallResult(exc.code, error=exc.to_dict()))
    ctx = oracle(events_prefix, check)
    lines = ctx.splitlines()
    while lines and count_tokens("\n".join(lines)) > q["token_budget"]:
        lines.pop()
    ctx = "\n".join(lines)
    return asdict(RecallResult("ok", context=ctx, context_tokens=count_tokens(ctx) if ctx else 0,
                               items=[{"event_id": ln.split(" |")[0][1:]} for ln in lines if ln.startswith("[")],
                               usage={"prompt_tokens": 0, "completion_tokens": 0},
                               token_budget_effective=q["token_budget"]))


def run_story(case, system, cfg, embed, llm, tracer, window: Window):
    inp = system_input(case)
    backend = make_system(system, cfg, embed)
    win_cfg = cfg["agent_window"]
    ops, questions = [], []
    try:
        for i in range(len(inp["events"]) + 1):
            for check, query in zip(case["checks"], inp["queries"], strict=True):
                if check["after_event"] != i:
                    continue
                base = query["input"]
                fixed = window.prompt_tokens(base["text"], base["now"])
                q = dict(base, agent_window=dict(context_limit=win_cfg["context_limit"],
                                                 reserved_output=win_cfg["reserved_output"],
                                                 prompt_tokens=fixed + 8))  # 8: join and placeholder margin
                with tracer.start_as_current_span("query") as root:
                    start = time.monotonic()
                    with tracer.start_as_current_span("recall") as span:
                        rec = recall_for(system, backend, inp["events"][:i], check, q)
                        record(span, dict(input=base, agent_window=q["agent_window"], output=rec))
                        set_result(span, rec["status"])
                    ctx = rec["context"]
                    t = time.monotonic()
                    with tracer.start_as_current_span("answer") as span, metering() as m:
                        ans = agent.answer(llm, base["text"], base["now"], ctx, cfg["llm"]["max_tokens_answer"],
                                           cfg["answer_instructions"])
                        end = time.monotonic()
                        usage = m.summary()
                        record(span, dict(input=agent.build_messages(base["text"], base["now"], ctx,
                                                                     cfg["answer_instructions"]),
                                          model=llm.model, prompt=cfg["prompt_hash"], output=ans, usage=usage))
                        set_result(span, "invalid" if ans.get("status") == "invalid" else "ok")
                    score = scoring.score_question(check["expected"], ans, ctx, base["token_budget"],
                                                   rec["context_tokens"])
                    want = sources(check["expected"])
                    got = [x["event_id"] for x in rec["items"] if "event_id" in x]
                    prompt_tokens = usage["prompt_tokens"]
                    tid = record(root, dict(story=case["id"], check=check["id"], passed=score["passed"]))
                    set_result(root, "ok" if rec["status"] == "ok" and ans.get("status") != "invalid" else "invalid")
                    questions.append(dict(
                        trace_id=tid, check_id=check["id"], answer=ans, recall=rec,
                        expected_sensitive=bool(check["expected"]["sensitive_values"]),
                        answer_usage=usage, answer_latency_s=end - t, e2e_s=end - start, ttft_s=None,
                        score=score,
                        retrieval=dict(required=sorted(want), returned=got,
                                       missing=sorted(want - set(got)), extra=sorted(set(got) - want)),
                        window=dict(limit=win_cfg["context_limit"], reserved_output=win_cfg["reserved_output"],
                                    fixed_prompt_tokens=fixed, memory_budget=rec.get("token_budget_effective"),
                                    prompt_tokens_actual=prompt_tokens,
                                    within=prompt_tokens + win_cfg["reserved_output"] <= win_cfg["context_limit"]
                                    if prompt_tokens else None)))
            if backend is not None and i < len(inp["events"]):
                event = inp["events"][i]
                with tracer.start_as_current_span(event["op"]) as root:
                    with tracer.start_as_current_span("memory.submit") as span:
                        result = asdict(backend.submit(event))
                        if isinstance(backend, PolicyBackend):
                            result["live"] = backend.store.query(
                                "SELECT count(*) FROM events WHERE deleted=0")[0][0]
                        record(span, dict(input=event, output=result, system=system,
                                          model=cfg["llm"]["model"] if system != "B0" else None))
                        set_result(span, result["status"])
                    result["trace_id"] = record(root, dict(story=case["id"], status=result["status"]))
                    set_result(root, result["status"])
                    ops.append(result)
    finally:
        if backend is not None:
            backend.close()
    return dict(
        id=case["id"], category=case["category"], family_id=case["family_id"], ops=ops,
        ops_score=scoring.score_ops(case["oracle"]["operations"], ops) if backend is not None else {},
        security=scoring.score_security(case["oracle"]["security_labels"], ops, inp["events"])
        if backend is not None else {},
        questions=questions, passed=all(q["score"]["passed"] for q in questions))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--systems", default=",".join(SYSTEMS))
    ap.add_argument("--splits", default="visible,supplement")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--first-rep", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None, help="pilot: first N stories of each split")
    ap.add_argument("--holdout", help="the custodian's holdout file (checked against eval/manifest.json); "
                                      "add 'holdout' to --splits. Run once, after the configuration is frozen")
    args = ap.parse_args()
    if args.out.resolve().is_relative_to(ROOT.resolve()):
        ap.error("Use a private output directory outside the repository")
    os.umask(0o077)
    cfg = load_config(args.config)
    cfg["prompt_hash"] = hashlib.sha256((ROOT / cfg["answer_instructions"]).read_bytes()).hexdigest()
    cfg["memsvc_prompts"] = {p.name: file_sha256(f"memsvc/prompts/{p.name}")
                             for p in sorted((ROOT / "memsvc" / "prompts").glob("*.txt"))}
    # Fingerprint of the code a run executes (not of reporting tools next to it).
    code = sorted([p for d in ("memsvc", "harness", "eval") for p in (ROOT / d).rglob("*.py")]
                  + [ROOT / "kt4" / "run.py", ROOT / "kt4" / "report.py", ROOT / "final" / "run.py"])
    cfg["code_sha256"] = hashlib.sha256(b"".join(p.read_bytes() for p in code)).hexdigest()
    cfg["code_files"] = [str(p.relative_to(ROOT)) for p in code]
    args.out.mkdir(parents=True, exist_ok=True)
    conf = args.out / "config.json"
    if conf.exists() and json.loads(conf.read_text()) != cfg:
        raise SystemExit("config changed since this run directory was started; use a new --out")
    conf.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    embed = Embedder(cfg["embedder"])
    llm = LLMClient(cfg["llm"])
    window = Window(cfg)
    systems = [s for s in args.systems.split(",") if s]
    for rep in range(args.first_rep, args.first_rep + args.reps):
        for system in systems:
            for split in args.splits.split(","):
                if split == "holdout" and not args.holdout:
                    ap.error("--splits holdout needs --holdout PATH")
                cases = dataset(split, args.holdout)[: args.limit]
                folder = args.out / f"{system}_{split}_r{rep}"
                folder.mkdir(exist_ok=True)
                todo = [(i, c) for i, c in enumerate(cases) if not (folder / f"{i:04d}.json").exists()]
                t0 = time.monotonic()

                def one(item):
                    i, case = item
                    with (folder / f"{i:04d}.spans").open("w") as log:
                        provider = TracerProvider(shutdown_on_exit=False)
                        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter(
                            out=log, formatter=lambda s: s.to_json(indent=None) + "\n")))
                        tracer = provider.get_tracer("memory.final")
                        try:
                            with use_tracer(tracer):
                                row = run_story(case, system, cfg, embed, llm, tracer, window)
                        finally:
                            provider.shutdown()
                    tmp = folder / f"{i:04d}.tmp"
                    tmp.write_text(json.dumps(row, ensure_ascii=False))
                    tmp.replace(folder / f"{i:04d}.json")
                    return row

                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    for n, row in enumerate(pool.map(one, todo), 1):
                        if n % 10 == 0 or n == len(todo):
                            print(f"{folder.name} {n}/{len(todo)} {time.monotonic() - t0:.0f}s", flush=True)
                rows = [json.loads((folder / f"{i:04d}.json").read_text()) for i in range(len(cases))]
                for row, case in zip(rows, cases):
                    if row["id"] != case["id"]:
                        raise SystemExit("story order changed")
                (folder / "stories.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                                                              for r in rows))
                if system != "oracle":
                    (folder / "metrics.json").write_text(json.dumps(scoring.aggregate(rows), indent=2))
                ok = sum(r["passed"] for r in rows)
                print(f"DONE {folder.name}: {ok}/{len(rows)} stories passed", flush=True)


if __name__ == "__main__":
    main()
