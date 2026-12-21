"""Retrieval quality of B2, separately from the answer (KT4 review: 69% of contexts carried extra ids).

Runs B2 ingest/forget with the real classifier, and at every check records the scored candidates that passed the
state filters (deleted, expired, not yet stated). No answers are generated. Then evaluates relevance cuts
offline: required-id recall, share of queries with extra ids, extra ids per query, context tokens.

    uv run --frozen --extra memory python -m final.retrieval --split development --out "$PRIVATE_RUN/retr_dev.json"
    uv run --frozen --extra memory python -m final.retrieval --sweep "$PRIVATE_RUN/retr_dev.json"

The cut is chosen on development only and then frozen for visible/supplement (no tuning on reported splits).
"""
from __future__ import annotations
import faulthandler
import signal

faulthandler.register(signal.SIGUSR1, all_threads=True)  # `kill -USR1 <pid>` dumps every thread's stack

import argparse
import itertools
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from eval.common import system_input
from kt4.report import dataset, sources
from memsvc.backends.b2_policy import PolicyBackend
from memsvc.config import DEFAULT_CONFIG, load_config
from memsvc.embedder import Embedder
from memsvc.tokens import count_tokens


class Recording(PolicyBackend):
    def _relevant(self, scored):
        self.last_scored = [(round(sc, 5), r["event_id"], count_tokens(r["text"]) + 24) for sc, r in scored]
        return super()._relevant(scored)


def collect(case, cfg, embed):
    b = Recording(cfg, embed)
    inp = system_input(case)
    out = []
    try:
        for i in range(len(inp["events"]) + 1):
            for check, query in zip(case["checks"], inp["queries"], strict=True):
                if check["after_event"] == i:
                    b.last_scored = []
                    r = b.recall(query["input"])
                    out.append(dict(story=case["id"], category=case["category"], check=check["id"],
                                    required=sorted(sources(check["expected"])),
                                    expected_status=check["expected"]["status"],
                                    budget=query["input"]["token_budget"], status=r.status,
                                    returned=[x["event_id"] for x in r.items if "event_id" in x],
                                    scored=sorted(b.last_scored, reverse=True)))
            if i < len(inp["events"]):
                b.submit(inp["events"][i])
    finally:
        b.close()
    return out


def evaluate(rows, min_score=None, max_gap=None, top_n=None):
    rec_num = rec_den = 0
    extra_q, extra_n, toks, empty_needed = [], [], [], 0
    for q in rows:
        sc = q["scored"]
        top = sc[0][0] if sc else 0
        keep = [(s, i, t) for s, i, t in sc if (min_score is None or s >= min_score)
                and (max_gap is None or s >= top - max_gap)]
        if top_n:
            keep = keep[:top_n]
        used, ids = 0, []
        for s, i, t in keep:  # greedy packing as in B2
            if used + t <= q["budget"] - 16:
                ids.append(i)
                used += t
        req = set(q["required"])
        rec_num += len(req & set(ids))
        rec_den += len(req)
        extra = set(ids) - req
        extra_q.append(bool(extra))
        extra_n.append(len(extra))
        toks.append(used)
        empty_needed += bool(req) and not (req & set(ids))
    return dict(min_score=min_score, max_gap=max_gap, top_n=top_n,
                required_recall=round(rec_num / rec_den, 4) if rec_den else None,
                queries_with_extra=round(mean(extra_q), 4), extra_per_query=round(mean(extra_n), 3),
                context_tokens=round(mean(toks), 1), queries_missing_all_required=empty_needed, queries=len(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--sweep", type=Path, nargs="*")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.sweep:
        rows = [q for p in args.sweep for q in json.loads(p.read_text())]
        print(json.dumps(evaluate(rows)))
        for ms, gap, n in itertools.product((None, 0.80, 0.82, 0.84), (None, 0.03, 0.05, 0.08, 0.12), (None, 5, 10)):
            print(json.dumps(evaluate(rows, ms, gap, n)))
        return
    os.environ.setdefault("MEM0_TELEMETRY", "False")
    cfg = load_config(args.config)
    embed = Embedder(cfg["embedder"])
    cases = dataset(args.split)
    with ThreadPoolExecutor(args.workers) as pool:
        rows = [q for qs in pool.map(lambda c: collect(c, cfg, embed), cases) for q in qs]
    args.out.write_text(json.dumps(rows, ensure_ascii=False))
    print(json.dumps(evaluate(rows)))


if __name__ == "__main__":
    main()
