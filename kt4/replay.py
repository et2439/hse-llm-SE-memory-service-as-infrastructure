"""Reconstruct a single query from OTel JSON lines or a synthetic archive."""

import argparse
import json
from pathlib import Path

from eval.common import read_jsonl
from harness.scoring import score_question
from kt4.report import dataset


def replay(path, key, cases):
    rows = read_jsonl(path)
    if path.name == "spans.jsonl":
        spans = [s for s in rows if s["context"]["trace_id"].removeprefix("0x") == key]
        (root,) = [s for s in spans if s["name"] == "query" and s["parent_id"] is None]
        children = {
            s["name"]: json.loads(s["attributes"]["record"])
            for s in spans
            if s["parent_id"] == root["context"]["span_id"]
        }
        data = json.loads(root["attributes"]["record"])
        story, check = data["story"], data["check"]
        rec, ans = children["recall"]["output"], children["answer"]["output"]
        passed = data["passed"]
    else:
        story, check = key.split("/")
        (row,) = [r for r in rows if r["id"] == story]
        (q,) = [item for item in row["questions"] if item["check_id"] == check]
        rec, ans, passed = q["recall"], q["answer"], q["score"]["passed"]
    (case,) = [c for c in cases if c["id"] == story]
    (query,) = [c for c in case["checks"] if c["id"] == check]
    score = score_question(
        query["expected"],
        ans,
        rec["context"],
        query["input"]["token_budget"],
        rec["context_tokens"],
    )
    if score["passed"] != passed:
        raise ValueError("Replay mismatch")
    return dict(
        story=story,
        check=check,
        source_ids=[x.get("event_id") for x in rec["items"] if "event_id" in x],
        status=ans["status"],
        expected=query["expected"]["status"],
        checks=score["checks"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("key")
    parser.add_argument("--holdout")
    args = parser.parse_args()
    print(
        json.dumps(
            replay(
                args.path,
                args.key,
                dataset(args.path.parent.name.split("_")[-2], args.holdout),
            )
        )
    )
