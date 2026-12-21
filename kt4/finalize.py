"""Audit complete KT4 runs offline before publishing aggregate results."""

import argparse
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from eval.common import read_jsonl, system_input
from harness.agent import build_messages
from harness.report import macro, paired_bootstrap, story_means
from harness.scoring import score_ops, score_security
from memsvc.config import file_sha256, KT3_CONFIG, load_config
from kt4.report import dashboard, dataset, summary

SYSTEMS = ("B0", "B1", "B1.1", "B2", "oracle")
SIZES = {"visible": 120, "holdout": 80, "supplement": 20}


def check_meter(span):
    attrs = span["attributes"]
    record = json.loads(attrs["record"])
    usage = (
        record.get("usage")
        if span["name"] == "answer"
        else record["output"].get("usage")
    )
    if not usage:
        raise ValueError("Missing usage")
    incoming, outgoing = usage["prompt_tokens"], usage["completion_tokens"]
    cost = (0.1 * incoming + 0.5 * outgoing) / 1e6
    if (
        incoming < 0
        or outgoing < 0
        or attrs.get("tokens.input") != incoming
        or attrs.get("tokens.output") != outgoing
        or attrs.get("cost.usd_equivalent") != cost
    ):
        raise ValueError("Inconsistent token or cost attributes")


def audit(folder, cases, system):
    config_path = folder.parent / "config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else None
    instructions = load_config(KT3_CONFIG)["answer_instructions"]
    if config is not None and (
        config.get("pilot") or config.get("prompt_hash") != file_sha256(instructions)
    ):
        raise ValueError("Pilot or unexpected prompt")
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
            for span in spans:
                if span is not root:
                    check_meter(span)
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
                    and children["answer"]["input"]
                    == build_messages(
                        source["text"],
                        source["now"],
                        item["recall"]["context"],
                        instructions,
                    )
                    and children["answer"]["model"]
                    and children["answer"]["prompt"]
                    and (
                        config is None
                        or (
                            children["answer"]["model"]
                            == config["llm"]["served_model_name"]
                            and children["answer"]["prompt"] == config["prompt_hash"]
                        )
                    )
                    and all(
                        math.isfinite(item[k]) and item[k] >= 0
                        for k in ("answer_latency_s", "e2e_s")
                    )
                    and (
                        item["ttft_s"] is None
                        or 0 <= item["ttft_s"] <= item["answer_latency_s"]
                    )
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


def evidence(question, expected):
    """Report observable symptoms only. Multiple allowed IDs are alternatives."""
    if question["score"]["passed"]:
        return "passed"
    rec = question["recall"]
    if rec["error"]:
        return "recall_error"
    if question["score"]["leak_context"]:
        return "leak_context"
    ids = {item["event_id"] for item in rec["items"] if "event_id" in item}
    if not ids.issuperset(expected["conflict_source_ids"]) or any(
        ids.isdisjoint(fact["source_ids"]) for fact in expected["required_facts"]
    ):
        return "missing_source_id"
    return "other_failure"


def vs_oracle(observations):
    counts = defaultdict(Counter)
    for outcomes in observations.values():
        reference = outcomes["oracle"]
        for system, outcome in outcomes.items():
            if system != "oracle" and outcome != "passed":
                key = "oracle_passed" if reference == "passed" else "oracle_failed"
                counts[system][outcome, key] += 1
    return {
        system: {
            reason: {
                key: values[reason, key] for key in ("oracle_passed", "oracle_failed")
            }
            for reason in sorted({k[0] for k in values})
        }
        for system, values in counts.items()
    }


def compare(repetitions):
    if not repetitions["B0"] or any(
        len(reps) != len(repetitions["B0"]) for reps in repetitions.values()
    ):
        raise ValueError("Unpaired repeats")
    means = {name: story_means(series) for name, series in repetitions.items()}
    for series in repetitions.values():
        reference = means["B0"]
        for rep in series:
            rows = rep["stories"]
            if (
                len(rows) != len(reference)
                or {s["id"] for s in rows} != reference.keys()
                or any(
                    (s["category"], s["family_id"])
                    != (reference[s["id"]]["category"], reference[s["id"]]["family"])
                    for s in rows
                )
            ):
                raise ValueError("Different paired samples")
    return {
        "macro": {k: macro(v) for k, v in means.items()},
        "paired": {
            f"{b}_vs_{a}": paired_bootstrap(means[a], means[b])
            for a, b in combinations(means, 2)
        },
    }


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
    observations = defaultdict(dict)
    seen = set()
    records = {}
    repetitions = {name: [] for name in SYSTEMS}
    for system in SYSTEMS:
        for rep in range(1, 4):
            full = []
            for split, group in cases.items():
                key = f"{system}_{split}_r{rep}"
                rows, records[key] = audit(runs / key, group, system)
                for row, case in zip(rows, group, strict=True):
                    if split != "supplement":
                        expected = {q["id"]: q["expected"] for q in case["checks"]}
                        for q in row["questions"]:
                            key_q = (rep, row["id"], q["check_id"])
                            observations[key_q][system] = evidence(
                                q, expected[q["check_id"]]
                            )
                    for item in row["ops"] + row["questions"]:
                        if item["trace_id"] in seen:
                            raise ValueError(f"{key}: reused trace")
                        seen.add(item["trace_id"])
                if split != "supplement":
                    full.extend(rows)
            repetitions[system].append(
                {
                    "stories": [
                        {k: row[k] for k in ("id", "category", "family_id", "passed")}
                        for row in full
                    ]
                }
            )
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
    result = {"runs": records, "full": comparison}
    if len(SYSTEMS) > 1:
        result["M1"] = compare(repetitions)
    if "oracle" in SYSTEMS:
        result["failed_questions_vs_oracle"] = vs_oracle(observations)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not (args.runs / "config.json").is_file():
        parser.error("Missing config.json")
    result = collect(args.runs, args.holdout)
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    page = dashboard(result["runs"], result["full"])
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (args.out / "summary.json").write_text(payload + "\n", encoding="utf-8")
    (args.out / "dashboard.html").write_text(page, encoding="utf-8")
