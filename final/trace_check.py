"""Trace completeness (KT4 review: a span was missing and the status was UNSET).

For every exported span of a run series: an explicit status (OK or ERROR, never UNSET), a parent that exists in
the same trace, exactly one root per trace; service spans (memsvc) carry no event or query text. Writes one full
forget trace (root -> memory.submit -> memory.forget -> every internal step) as a public sample.

    uv run --frozen python -m final.trace_check --series "$PRIVATE_RUN/B2_supplement_r2" --sample results/final/trace_forget.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

HARNESS = {"query", "recall", "answer", "ingest", "forget", "memory.submit"}  # these carry the synthetic record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", type=Path, nargs="+", required=True)
    ap.add_argument("--sample", type=Path)
    args = ap.parse_args()
    report = {}
    sample = None
    for series in args.series:
        spans = [json.loads(line) for f in sorted(series.glob("*.spans")) for line in f.read_text().splitlines()]
        traces = defaultdict(list)
        for s in spans:
            traces[s["context"]["trace_id"]].append(s)
        status = Counter(s["status"]["status_code"] for s in spans)
        orphans = roots_bad = text_in_service = 0
        for tid, ss in traces.items():
            ids = {s["context"]["span_id"] for s in ss}
            orphans += sum(1 for s in ss if s["parent_id"] and s["parent_id"] not in ids)
            roots_bad += sum(1 for s in ss if not s["parent_id"]) != 1
            for s in ss:
                if s["name"] not in HARNESS and "record" in (s.get("attributes") or {}):
                    text_in_service += 1
            names = {s["name"] for s in ss}
            if sample is None and {"memory.forget", "forget.match", "forget.cleanup", "llm.resolve_forget"} <= names:
                sample = sorted(ss, key=lambda s: s["start_time"])
        report[series.name] = dict(spans=len(spans), traces=len(traces), status=dict(status), orphans=orphans,
                                   traces_without_single_root=roots_bad, service_spans_with_text=text_in_service,
                                   span_names=dict(Counter(s["name"] for s in spans)))
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if args.sample and sample:
        args.sample.parent.mkdir(parents=True, exist_ok=True)
        args.sample.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in sample))
        print(f"sample trace {sample[0]['context']['trace_id']}: {len(sample)} spans -> {args.sample}")


if __name__ == "__main__":
    main()
