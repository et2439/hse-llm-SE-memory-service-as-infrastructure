"""Does extra memory hurt the answer? (KT4 review.) Re-answers B2's own contexts with only the reference lines.

For every question whose B2 context already held all required ids and at least one extra id, the same answer
agent gets the same lines (same rendering and policy marks) minus the extra ones. Pass rates on the same
questions are compared; the difference is the effect of the extra records alone, with memory recall fixed.

    uv run --frozen --extra memory python -m final.ablate --run "$PRIVATE_RUN/B2_visible_r1" --split visible
"""
from __future__ import annotations
import faulthandler
import signal

faulthandler.register(signal.SIGUSR1, all_threads=True)  # `kill -USR1 <pid>` dumps every thread's stack

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from harness import agent, scoring
from kt4.report import dataset
from memsvc.config import DEFAULT_CONFIG, load_config
from memsvc.llm import LLMClient
from memsvc.tokens import count_tokens

LINE_ID = re.compile(r"^\[([^\s|\]]+) \|")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cfg = load_config(args.config)
    llm = LLMClient(cfg["llm"])
    checks = {(c["id"], k["id"]): k for c in dataset(args.split) for k in c["checks"]}
    stories = [json.loads(line) for line in (args.run / "stories.jsonl").read_text().splitlines()]
    todo = []
    for s in stories:
        for q in s["questions"]:
            r = q["retrieval"]
            if r["required"] and not r["missing"] and r["extra"]:
                todo.append((s, q))

    def one(item):
        s, q = item
        check = checks[(s["id"], q["check_id"])]
        keep = set(q["retrieval"]["required"])
        lines = [ln for ln in q["recall"]["context"].splitlines()
                 if (m := LINE_ID.match(ln)) and m.group(1) in keep]
        ctx = "\n".join(lines)
        inp = check["input"]
        ans = agent.answer(llm, inp["text"], inp["now"], ctx, cfg["llm"]["max_tokens_answer"],
                           cfg["answer_instructions"])
        score = scoring.score_question(check["expected"], ans, ctx, inp["token_budget"], count_tokens(ctx))
        return dict(story=s["id"], category=s["category"], check=q["check_id"], extra=len(q["retrieval"]["extra"]),
                    with_extra=q["score"]["passed"], gold_only=score["passed"],
                    status_with_extra=q["answer"]["status"], status_gold_only=ans.get("status"))

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(one, todo))
    out = args.run / "ablation_gold_only.json"
    summary = dict(questions=len(rows), passed_with_extra=sum(r["with_extra"] for r in rows),
                   passed_gold_only=sum(r["gold_only"] for r in rows),
                   fixed_by_removing_extra=sum(r["gold_only"] and not r["with_extra"] for r in rows),
                   broken_by_removing_extra=sum(r["with_extra"] and not r["gold_only"] for r in rows))
    by_cat = {}
    for r in rows:
        c = by_cat.setdefault(r["category"], [0, 0, 0])
        c[0] += 1
        c[1] += r["with_extra"]
        c[2] += r["gold_only"]
    summary["by_category"] = {k: dict(questions=v[0], with_extra=v[1], gold_only=v[2]) for k, v in sorted(by_cat.items())}
    out.write_text(json.dumps(dict(summary=summary, rows=rows), ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
