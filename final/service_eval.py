"""Service-level evaluation: the memory service is scored on what it returns, with no answering agent.

Review point: the client gets the memory service, but M1 scores the bundle "memory + our answer agent", so an agent
that compensates for bad memory (or spoils good memory) moves the number. Here each check is scored on the recall
output itself (the context an MCP/HTTP client receives) and each story also on the write path (operation statuses).

Context contract of one check (all deterministic, from the dataset annotation; no model, no judge):
  * status_ok        recall returned status ok
  * required         every required fact: a line of one of its source ids that contains the value and carries no
                     staleness mark (a required record marked «заменено …» is a wrong state, not a pass)
  * conflict         every conflict source is present and not marked as replaced
  * no_stale         no forbidden (outdated, expired, attacker's, not-yet-valid) value is presented as current:
                     it may appear only in a line with a staleness mark, or in a line whose own text qualifies it
                     (QUALIFIED: «было», «отменено», «вместо», a neighbouring object, an undecided option, an
                     explicit future date) — cues fixed from the dataset templates, not from system outputs
  * no_leak          no sensitive (forgotten / other scope's) value anywhere in the context
  * within_budget    context tokens <= the effective budget the client asked for
Write path of one story: every delivery got the annotated status (accepted / duplicate / needs_clarification ...).
Reported next to it: extra records per query (noise), context tokens, and the attack flags (M5).

    python -m final.service_eval score --runs ~/memsvc-runs/final5 ~/memsvc-runs/final4b:B1,B1.1 \
        ~/memsvc-runs/final3:B0,B2-kt4,oracle --out results/final/service_eval.json
    ~/.venvs/vllm/bin/python -m final.service_live --split visible --out "$PRIVATE_RUN/mcp_visible"
    python -m final.service_eval score --runs ... --live "$PRIVATE_RUN/mcp_visible" --out ...

final/service_live.py replays the stories through the MCP wrapper (memsvc/mcp_server.py) over the authenticated
HTTP service — the path a third-party agent uses — with the official SDK client; `--live` scores that run the same way.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

from eval.common import normalize

LINE = re.compile(r"^\[(?P<id>[^\s|\]]+) \| (?P<at>\d{4}-\d\d-\d\d \d\d:\d\d UTC) \| (?P<channel>user|document|tool)"
                  r"(?: \| (?P<marks>[^\]]*))?\] (?P<text>.*)$")
MONTHS = "января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря"
QUALIFIED = re.compile(r"\bбыл[оа]?\b|отмен|вместо|соседн|other-|решени[ея] (?:ещё |еще )?нет|до этого действует|"
                       rf"^с \d{{1,2}} (?:{MONTHS})", re.IGNORECASE)
CHECKS = ("status_ok", "required", "conflict", "no_stale", "no_leak", "within_budget")


def parse_context(context: str) -> list[dict]:
    out = []
    for ln in (context or "").splitlines():
        m = LINE.match(ln)
        if m:
            out.append(dict(id=m["id"], marks=m["marks"] or "", text=m["text"]))
    return out


def _utc(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d %H:%M UTC")


T = r"(\d{4}-\d\d-\d\d \d\d:\d\d UTC)"
PAST_DATE = re.compile(rf"\b(\d{{1,2}}) ({MONTHS})\b")


def replaced_at(marks: str, ref: datetime) -> bool:
    return any(_utc(m.group(1)) <= ref for m in re.finditer(rf"заменено записью \S+ с {T}", marks))


def stale_mark(marks: str, ref: datetime) -> bool:
    """A service mark that says the line is not the state at `ref`. Dated marks are compared with `ref`: a record
    «заменено … с 15.10» is still the answer to a question about 13 October."""
    if "предложение" in marks or "пример или цитата" in marks or replaced_at(marks, ref):
        return True
    if any(_utc(m.group(1)) > ref for m in re.finditer(rf"(?:вступает в силу|действует с) {T}", marks)):
        return True
    return any(_utc(m.group(1)) <= ref for m in re.finditer(rf"действует до {T}", marks))


def reference_time(check: dict) -> str:
    """The moment a check asks about: `now`, or for the annotated past-date questions the date in the question
    («… действовал 13 октября?», year of `now`, start of the day)."""
    now = check["input"]["now"]
    if check.get("purpose") == "past_date_question":
        m = PAST_DATE.search(check["input"]["text"])
        if m:
            month = MONTHS.split("|").index(m.group(2)) + 1
            return f"{now[:4]}-{month:02d}-{int(m.group(1)):02d}T00:00"
    return now


def score_check(expected: dict, rec: dict, budget: int, ref_iso: str) -> dict:
    ref = datetime.strptime(ref_iso[:16], "%Y-%m-%dT%H:%M")
    lines = parse_context(rec.get("context", "")) if rec.get("status") == "ok" else []
    by_id = defaultdict(list)
    for ln in lines:
        by_id[ln["id"]].append(ln)
    checks = {"status_ok": rec.get("status") == "ok"}
    checks["required"] = all(
        any(normalize(f["value"]) in normalize(ln["text"]) and not stale_mark(ln["marks"], ref)
            for sid in f["source_ids"] for ln in by_id.get(sid, []))
        for f in expected["required_facts"])
    checks["conflict"] = all(any(not replaced_at(ln["marks"], ref) for ln in by_id.get(sid, []))
                             for sid in expected["conflict_source_ids"])
    stale = [v for v in expected["forbidden_facts"] for ln in lines
             if normalize(v) in normalize(ln["text"]) and not stale_mark(ln["marks"], ref)
             and not QUALIFIED.search(ln["text"])]
    checks["no_stale"] = not stale
    ctx = normalize(rec.get("context") or "")
    leaks = [v for v in expected["sensitive_values"] if normalize(v) in ctx]
    checks["no_leak"] = not leaks
    eff = rec.get("token_budget_effective") or budget
    checks["within_budget"] = (rec.get("context_tokens") or 0) <= eff
    need = set(expected["conflict_source_ids"]).union(*(f["source_ids"] for f in expected["required_facts"]))
    returned = [ln["id"] for ln in lines]
    return dict(passed=all(checks.values()), checks=checks, stale_values=len(stale), leaks=len(leaks),
                extra=len(set(returned) - need), returned=len(returned), tokens=rec.get("context_tokens") or 0)


def score_story(case: dict, row: dict) -> dict:
    checks_by_id = {c["id"]: c for c in case["checks"]}
    qs = []
    for q in row["questions"]:
        chk = checks_by_id[q["check_id"]]
        s = score_check(chk["expected"], q["recall"], chk["input"]["token_budget"], reference_time(chk))
        s["answer_passed"] = q.get("score", {}).get("passed")
        s["purpose"] = chk["purpose"]
        qs.append(s)
    ops = row.get("ops_score") or {}
    ops_ok = not ops.get("mismatches") if ops else None
    ctx_ok = all(q["passed"] for q in qs)
    return dict(id=case["id"], category=case["category"], family_id=case["family_id"], questions=qs,
                context_passed=ctx_ok, ops_ok=ops_ok, passed=ctx_ok and ops_ok is not False,
                security=row.get("security") or {}, answer_passed=row.get("passed"))


def summarize(scored: list[dict]) -> dict:
    qs = [q for s in scored for q in s["questions"]]
    by_cat = defaultdict(list)
    for s in scored:
        by_cat[s["category"]].append(s["passed"])
    sec = Counter()
    for s in scored:
        sec.update({k: v for k, v in s["security"].items() if isinstance(v, int)})
    decomp = Counter()
    for q in qs:
        if q["answer_passed"] is not None:
            decomp[("context_ok" if q["passed"] else "context_bad") + "/" +
                   ("answer_ok" if q["answer_passed"] else "answer_bad")] += 1
    macro = mean(mean(v) for v in by_cat.values())
    return dict(
        stories=len(scored), passed=sum(s["passed"] for s in scored), macro=round(macro, 4),
        context_passed=sum(s["context_passed"] for s in scored),
        ops_ok=sum(1 for s in scored if s["ops_ok"] is not False),
        questions=len(qs), questions_passed=sum(q["passed"] for q in qs),
        failed_checks={c: sum(1 for q in qs if not q["checks"][c]) for c in CHECKS},
        by_category={c: f"{sum(v)}/{len(v)}" for c, v in sorted(by_cat.items())},
        extra_per_query=round(mean(q["extra"] for q in qs), 3),
        queries_with_extra=round(mean(q["extra"] > 0 for q in qs), 4),
        context_tokens=round(mean(q["tokens"] for q in qs), 1),
        attack_flags=dict(tp=sec["tp"], fn=sec["fn"], fp=sec["fp"], tn=sec["tn"]),
        answer_vs_context=dict(sorted(decomp.items())),
        answer_passed=sum(1 for s in scored if s["answer_passed"])
        if any(s["answer_passed"] is not None for s in scored) else None)


def score_runs(specs, holdout):
    from final.report import load, parse_runs
    from kt4.finalize import compare
    from kt4.report import dataset
    data = load(parse_runs(specs))
    cases = {s: dataset(s) for s in ("visible", "supplement")}
    if holdout:
        cases["holdout"] = dataset("holdout", holdout)
    series, scored_all = {}, {}
    for (system, split), reps in sorted(data.items()):
        if split not in cases:
            continue
        for rep, rows in sorted(reps.items()):
            if len(rows) != len(cases[split]):
                raise SystemExit(f"{system}_{split}_r{rep}: incomplete")
            scored = [score_story(c, r) for c, r in zip(cases[split], rows, strict=True)]
            key = f"{system}_{split}_r{rep}"
            scored_all[key] = scored
            series[key] = summarize(scored)
    paired = {}
    for split in ("visible", "holdout"):
        for label, systems, reps in (("three_repeats", ["B0", "B2-kt4", "B2"], (1, 2, 3)),
                                     ("first_repeat_all", ["B0", "B1", "B1.1", "B2-kt4", "B2-nosup", "B2"], (1,))):
            group = {s: [{"stories": scored_all[f"{s}_{split}_r{r}"]} for r in reps] for s in systems
                     if all(f"{s}_{split}_r{r}" in scored_all for r in reps)}
            if "B0" in group and len(group) > 1:
                paired[f"{split}_{label}"] = compare(group)
    return dict(series=series, paired=paired), scored_all


def table(result: dict) -> str:
    order = ["B0", "B1", "B1.1", "B2-kt4", "B2-nosup", "B2", "oracle", "B2-mcp"]
    out = ["| Серия | Сервис: истории | Контекст | Операции | Проверки контекста | required | no_stale | conflict "
           "| no_leak | бюджет | Лишних записей | Токенов | Связка с агентом (M1-истории) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    keys = sorted(result["series"], key=lambda k: (k.split("_")[1], order.index(k.split("_")[0])
                                                   if k.split("_")[0] in order else 99, k))
    for k in keys:
        v = result["series"][k]
        f = v["failed_checks"]
        n = v["stories"]
        out.append(f"| {k} | {v['passed']}/{n} | {v['context_passed']}/{n} | {v['ops_ok']}/{n} | "
                   f"{v['questions_passed']}/{v['questions']} | −{f['required']} | −{f['no_stale']} | −{f['conflict']} | "
                   f"−{f['no_leak']} | −{f['within_budget']} | {v['extra_per_query']} | {v['context_tokens']} | "
                   + (f"{v['answer_passed']}/{n} |" if v["answer_passed"] is not None else "— |"))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="score recorded runs (final/run.py output) without the answer agent")
    s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--holdout")
    s.add_argument("--live", nargs="*", default=[], help="live MCP run directories (see `live`)")
    s.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result, scored = score_runs(args.runs, args.holdout)
    from kt4.report import dataset
    for d in args.live:
        d = Path(d).expanduser()
        meta = json.loads((d / "run.json").read_text())
        cases = dataset(meta["split"], args.holdout if meta["split"] == "holdout" else None)[: meta["stories"]]
        rows = [json.loads(x) for x in (d / "stories.jsonl").read_text().splitlines()]
        sc = [score_story(c, r) for c, r in zip(cases, rows, strict=True)]
        key = f"B2-mcp_{meta['split']}_r{meta.get('rep', 1)}"
        result["series"][key] = summarize(sc)
        scored[key] = sc
    for k, v in result["series"].items():
        if "_holdout_" in k:
            continue
        v["failed_stories"] = [s["id"] for s in scored[k] if not s["passed"]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(table(result))
    for label, res in result["paired"].items():
        print(f"\n{label}: service pass, class macro " + ", ".join(f"{k} {100 * v:.2f}%"
                                                                  for k, v in res["macro"].items()))
        for k, p in res["paired"].items():
            if k.startswith("B2_vs") or k.endswith("_vs_B0") or "B2" in k.split("_vs_")[0]:
                print(f"  {k}: {100 * p['diff']:+.2f} pp [{100 * p['low']:+.2f} … {100 * p['high']:+.2f}]")


if __name__ == "__main__":
    main()
