"""Audit complete KT4 runs offline before publishing aggregate results."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from eval.common import read_jsonl, system_input
from harness.scoring import score_ops, score_security
from kt4.report import dashboard, dataset, summary

SYSTEMS = ("B0", "B1", "B1.1", "B2", "oracle")
SIZES = {"visible": 120, "holdout": 80, "supplement": 20}


def audit(folder, cases, system):
    rows = read_jsonl(folder / "stories.jsonl")
    if [r["id"] for r in rows] != [c["id"] for c in cases]:
        raise ValueError(f"{folder.name}: incomplete or reordered stories")
    traces = defaultdict(list)
    for span in read_jsonl(folder / "spans.jsonl"):
        traces[span["context"]["trace_id"].removeprefix("0x")].append(span)
    for row, case in zip(rows, cases, strict=True):
        inputs = system_input(case)
        events = [] if system == "oracle" else inputs["events"]
        checks = sorted(
            zip(case["checks"], inputs["queries"], strict=True),
            key=lambda pair: pair[0]["after_event"],
        )
        if len(row["ops"]) != len(events) or [
            q["check_id"] for q in row["questions"]
        ] != [c["id"] for c, _ in checks]:
            raise ValueError(
                f"{folder.name}: incomplete operations or unexpected checks"
            )
        if any(row[k] != case[k] for k in ("category", "family_id")):
            raise ValueError("Unexpected story metadata")
        ops_score = (
            score_ops(case["oracle"]["operations"], row["ops"])
            if system != "oracle"
            else {}
        )
        security = (
            score_security(case["oracle"]["security_labels"], row["ops"], events)
            if system != "oracle"
            else {}
        )
        if row["ops_score"] != ops_score or row["security"] != security:
            raise ValueError("Inconsistent operation or security score")
        expected = events + [q["input"] for _, q in checks]
        for item, source in zip(row["ops"] + row["questions"], expected, strict=True):
            spans = traces.pop(item["trace_id"], [])
            roots = [s for s in spans if s["parent_id"] is None]
            if len(roots) != 1:
                raise ValueError("Missing or duplicate trace root")
            root = roots[0]
            data = json.loads(root["attributes"]["record"])
            children = {
                s["name"]: json.loads(s["attributes"]["record"])
                for s in spans
                if s["parent_id"] == root["context"]["span_id"]
            }
            valid = (
                data["story"] == row["id"]
                and len(children) + 1 == len(spans)
                and root["name"] == item.get("op", "query")
            )
            if "check_id" in item:
                valid = (
                    valid
                    and data["check"] == item["check_id"]
                    and data["passed"] == item["score"]["passed"]
                    and set(children) == {"answer", "recall"}
                    and children["recall"]["input"] == source
                    and children["answer"]["usage"] == item["answer_usage"]
                    and children["answer"]["ttft_s"] == item["ttft_s"]
                    and all(children[k]["output"] == item[k] for k in children)
                )
            else:
                valid = (
                    valid
                    and data["status"] == item["status"]
                    and set(children) == {"memory.submit"}
                    and children["memory.submit"]["system"] == system
                    and children["memory.submit"]["input"] == source
                    and children["memory.submit"]["output"]
                    == {k: v for k, v in item.items() if k != "trace_id"}
                )
            if not valid:
                raise ValueError(f"{folder.name}: inconsistent trace")
    if traces:
        raise ValueError("Unmatched traces")
    return rows, summary(rows, cases)


def spread(values):
    if len(values) != 3:
        raise ValueError("Three repeats required")
    return {"mean": mean(values), "min": min(values), "max": max(values)}


def collect(runs, holdout):
    cases = {s: dataset(s, holdout) for s in SIZES}
    if any(
        len({c["id"] for c in cases[s]}) != n or len(cases[s]) != n
        for s, n in SIZES.items()
    ):
        raise ValueError("Unexpected dataset size")
    for system in SYSTEMS:
        for rep in range(1, 4):
            for split in cases:
                for file in ("stories.jsonl", "spans.jsonl"):
                    path = runs / f"{system}_{split}_r{rep}" / file
                    if not path.is_file():
                        raise ValueError(f"Incomplete run: {path.parent.name}/{file}")
    seen = set()
    records = {}
    for system in SYSTEMS:
        for rep in range(1, 4):
            full = []
            for split, group in cases.items():
                key = f"{system}_{split}_r{rep}"
                rows, records[key] = audit(runs / key, group, system)
                for row in rows:
                    for item in row["ops"] + row["questions"]:
                        if item["trace_id"] in seen:
                            raise ValueError(f"{key}: reused trace")
                        seen.add(item["trace_id"])
                if split != "supplement":
                    full.extend(rows)
            records[f"{system}_full_r{rep}"] = summary(
                full, cases["visible"] + cases["holdout"]
            )
    comparison = {}
    for system in SYSTEMS:
        series = [records[f"{system}_full_r{i}"] for i in range(1, 4)]
        comparison[system] = {
            k: spread([r[k] for r in series])
            for k in series[0]
            if all(isinstance(r[k], (float, int)) for r in series)
        }
        comparison[system]["Отличие от B0, п.п."] = spread(
            [
                r["Успех, %"] - records[f"B0_full_r{i}"]["Успех, %"]
                for i, r in enumerate(series, 1)
            ]
        )
    return {"runs": records, "full": comparison}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = collect(args.runs, args.holdout)
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    page = dashboard(result["runs"], result["full"])
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (args.out / "summary.json").write_text(payload + "\n", encoding="utf-8")
    (args.out / "dashboard.html").write_text(page, encoding="utf-8")
