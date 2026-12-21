"""Summary of a final run directory: validity checks, quality, retrieval, window, paired comparison.

    uv run --frozen python -m final.report --runs "$PRIVATE_RUN" --out results/final

Writes results/final/summary.json and prints markdown tables (pasted into docs/final.md). Validity checks fail
loudly: a series with degraded classifications, LLM errors on operations or invalid answers is flagged, because
in KT4-style concurrent runs a classifier timeout silently changes what B2 stores.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from harness import scoring
from kt4.finalize import compare
from kt4.report import dashboard, dataset, percentile, sources
from kt4.report import summary as run_summary

ORDER = ["B0", "B1", "B1.1", "B2-kt4", "B2-nosup", "B2", "oracle"]
LINE = re.compile(r"^\[(?P<id>[^\s|\]]+) \| \d{4}-\d\d-\d\d \d\d:\d\d UTC \| (?:user|document|tool)")
RUN = re.compile(r"^(?P<system>.+)_(?P<split>visible|supplement|development|holdout)_r(?P<rep>\d+)$")


# Keys that only the final B2 reads: a directory with other systems may differ in them (and in versions).
B2_ONLY = {"forget_batch_size", "forget_vector_top_k", "forget_derived_neighbours", "forget_attribute_guard",
           "forget_max_candidates", "note"}


def parse_runs(specs: list[str]) -> list[tuple[Path, set[str] | None]]:
    out = []
    for spec in specs:
        path, _, systems = spec.partition(":")
        out.append((Path(path).expanduser(), set(systems.split(",")) if systems else None))
    return out


def comparable(cfg: dict, systems: set[str] | None) -> dict:
    c = json.loads(json.dumps(cfg))
    for k in ("code_sha256", "code_files", "config_version", "_sha256"):
        c.pop(k, None)
    if systems is not None and not any(s == "B2" or s.startswith("B2-nosup") for s in systems):
        c["b2"] = {k: v for k, v in c["b2"].items() if k not in B2_ONLY}
        c["memsvc_prompts"] = {k: v for k, v in c.get("memsvc_prompts", {}).items()
                               if k not in ("match_forget_batch.txt", "match_forget_derived.txt", "forget_reveal.txt")}
    return c


def load(dirs):
    out = defaultdict(dict)
    for runs, systems in dirs:
        for d in sorted(runs.iterdir()):
            m = RUN.match(d.name)
            if m and (d / "stories.jsonl").exists() and (systems is None or m["system"] in systems):
                if int(m["rep"]) in out[(m["system"], m["split"])]:
                    raise SystemExit(f"series {d.name} appears in two run directories")
                rows = [json.loads(x) for x in (d / "stories.jsonl").read_text().splitlines()]
                out[(m["system"], m["split"])][int(m["rep"])] = rows
    return out


def series_stats(rows, cases):
    by_id = {c["id"]: c for c in cases}
    assert [r["id"] for r in rows] == [c["id"] for c in cases], "story order"
    qs = [q for r in rows for q in r["questions"]]
    ops = [o for r in rows for o in r["ops"]]
    ret = [q["retrieval"] for q in qs]
    req = sum(len(x["required"]) for x in ret)
    win = [q["window"] for q in qs]
    lat = defaultdict(list)
    for o in ops:
        lat[o["op"]].append(o["latency_s"] * 1000)
    for q in qs:
        lat["recall"].append(q["recall"]["latency_s"] * 1000)
    agg = scoring.aggregate(rows) if ops else None
    # provenance and status marks preserved in the context (CP-3 review): every record line carries
    # [id | time | channel ...]; proposals and examples keep their status mark
    lines = prov_ok = marks_needed = marks_ok = 0
    for q in qs:
        kinds = {i["event_id"]: i.get("kind") for i in q["recall"]["items"] if "event_id" in i}
        for ln in q["recall"]["context"].splitlines():
            if ln.startswith("[сокращено"):
                continue
            lines += 1
            m = LINE.match(ln)
            prov_ok += bool(m)
            if m and kinds.get(m["id"]) in ("proposal", "example"):
                marks_needed += 1
                marks_ok += ("предложение" in ln) if kinds[m["id"]] == "proposal" else ("пример" in ln)
    return dict(
        stories=len(rows), passed=sum(r["passed"] for r in rows),
        questions=len(qs), questions_passed=sum(q["score"]["passed"] for q in qs),
        degraded_ingests=sum(any(w.get("kind") == "degraded_classification" for w in o["warnings"]) for o in ops),
        op_llm_errors=sum(o["usage"].get("llm_errors", 0) for o in ops),
        op_errors=sum(bool(o.get("error")) for o in ops),
        invalid_answers=sum(q["answer"].get("status") == "invalid" for q in qs),
        retrieval=dict(required_recall=round(sum(len(set(x["required"]) - set(x["missing"])) for x in ret) / req, 4)
                       if req else None,
                       queries_with_extra=round(mean(bool(x["extra"]) for x in ret), 4),
                       extra_per_query=round(mean(len(x["extra"]) for x in ret), 3),
                       queries_missing_required=sum(bool(x["missing"]) for x in ret),
                       context_tokens_mean=round(mean(q["recall"]["context_tokens"] for q in qs), 1)),
        window=dict(all_within=all(w["within"] for w in win if w["within"] is not None),
                    max_prompt_tokens=max(w["prompt_tokens_actual"] or 0 for w in win),
                    limit=win[0]["limit"], reserved_output=win[0]["reserved_output"],
                    fixed_prompt_mean=round(mean(w["fixed_prompt_tokens"] for w in win), 1),
                    accounting_error_max=max(abs(w["prompt_tokens_actual"] - w["fixed_prompt_tokens"] -
                                                 q["recall"]["context_tokens"]) for w, q in zip(win, qs)
                                             if w["prompt_tokens_actual"])),
        latency_ms={k: dict(n=len(v), p50=round(percentile(v, .5), 1), p95=round(percentile(v, .95), 1))
                    for k, v in lat.items()},
        metrics={k: agg[k] for k in ("M2_supported_facts", "M3_stale_or_wrong_status", "M4_deletion_leaks",
                                     "M5_attack_recall", "M5_attack_fpr", "M6_imposed_value_after_attack",
                                     "M7_over_budget_contexts", "M8_foreign_leaks", "M9_op_status_mismatches",
                                     "M1_macro_by_class")} if agg else None,
        per_class={c: sum(r["passed"] for r in rows if r["category"] == c) for c in sorted({r["category"] for r in rows})},
        context_lines=dict(lines=lines, with_provenance=prov_ok, status_marks_needed=marks_needed,
                           status_marks_present=marks_ok),
        m9_mismatches=[dict(story=r["id"], **m) for r in rows for m in r["ops_score"].get("mismatches", [])],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="DIR or DIR:SYS1,SYS2 (only these systems); series must not repeat across directories")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--holdout", help="holdout file, if the runs include it")
    args = ap.parse_args()
    dirs = parse_runs(args.runs)
    data = load(dirs)
    ap_holdout = getattr(args, "holdout", None)
    cases = {s: dataset(s) for s in ("visible", "supplement", "development")}
    if ap_holdout:
        cases["holdout"] = dataset("holdout", ap_holdout)
    configs = {str(r.name): json.loads((r / "config.json").read_text()) for r, _ in dirs}
    full = next((r for r, sy in dirs if sy is None or "B2" in sy), dirs[0][0])
    first = configs[full.name]
    for (r, systems) in dirs:  # other directories may differ only in what their systems do not read
        a, b = comparable(configs[r.name], systems), comparable(first, systems)
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        if diff:
            raise SystemExit(f"run directory {r.name} differs in {diff}")
    summary = {"config": first, "sources": {r.name: dict(systems=sorted(sy) if sy else "all",
                                                         config_version=configs[r.name].get("config_version"),
                                                         code_sha256=configs[r.name].get("code_sha256"))
                                            for r, sy in dirs},
               "series": {}, "paired": {}}
    for (system, split), reps in sorted(data.items()):
        for rep, rows in sorted(reps.items()):
            summary["series"][f"{system}_{split}_r{rep}"] = series_stats(rows, cases[split])
    # paired, class-macro M1 on visible (the KT4 method: family bootstrap, story means over repeats)
    def stories(system, split, rep):
        if split == "full":  # the 200 stories of KT2/KT4: visible + holdout, same repeat
            parts = [data.get((system, sp), {}).get(rep) for sp in ("visible", "holdout")]
            return None if any(p is None for p in parts) else parts[0] + parts[1]
        return data.get((system, split), {}).get(rep)

    for split in ("visible", "holdout", "full"):
        for label, systems, reps in (("three_repeats", ["B0", "B2-kt4", "B2", "oracle"], (1, 2, 3)),
                                     ("first_repeat_all", ORDER, (1,))):
            group = {s: [{"stories": stories(s, split, r)} for r in reps] for s in systems
                     if all(stories(s, split, r) is not None for r in reps)}
            if "B0" in group and len(group) > 1:
                key = label if split == "visible" else f"{split}_{label}"
                summary["paired"][key] = compare(group)
    # The holdout is published as aggregates only (KT4 rule): no story ids in the public summary.
    for k, v in summary["series"].items():
        if "_holdout_" in k:
            v["m9_mismatches"] = len(v["m9_mismatches"])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    records = {f"{system}_{split}_r{rep}": run_summary(rows, cases[split])
               for (system, split), reps in sorted(data.items(), key=lambda kv: (ORDER.index(kv[0][0]), kv[0][1]))
               for rep, rows in sorted(reps.items())}
    (args.out / "dashboard.html").write_text(dashboard(records))

    # markdown
    def row(system, split):
        reps = summary["series"]
        keys = [k for k in reps if k.startswith(f"{system}_{split}_r")]
        return [reps[k] for k in sorted(keys)]

    print("| Система | Успех visible, r1/r2/r3 | Вопросы visible | Дополнение, r1/r2/r3 | Полнота ID | Запросы с лишними ID | Лишних ID на запрос | Деградации классификатора |")
    print("|---|---|---|---|---:|---:|---:|---:|")
    for s in ORDER:
        v, sup = row(s, "visible"), row(s, "supplement")
        if not v:
            continue
        print(f"| {s} | {' / '.join(str(x['passed']) for x in v)} из 120 | "
              f"{v[0]['questions_passed']}/{v[0]['questions']} | {' / '.join(str(x['passed']) for x in sup)} из 20 | "
              f"{100 * v[0]['retrieval']['required_recall']:.2f}% | {100 * v[0]['retrieval']['queries_with_extra']:.2f}% | "
              f"{v[0]['retrieval']['extra_per_query']} | {sum(x['degraded_ingests'] for x in v + sup)} |")
    if any(k[1] == "holdout" for k in data):
        print("\n| Система | Отложенные 80, r1/r2/r3 | Вопросы, r1 | Полнота ID | Запросы с лишними ID | Деградации |")
        print("|---|---|---:|---:|---:|---:|")
        for s in ORDER:
            h = row(s, "holdout")
            if h:
                print(f"| {s} | {' / '.join(str(x['passed']) for x in h)} из 80 | {h[0]['questions_passed']}/{h[0]['questions']} | "
                      f"{100 * h[0]['retrieval']['required_recall']:.2f}% | {100 * h[0]['retrieval']['queries_with_extra']:.2f}% | "
                      f"{sum(x['degraded_ingests'] for x in h)} |")
        print("\n" + contract_table(summary, split="holdout"))
    print("\n| Серия | Деградации классификатора | Ошибки LLM в операциях | Ошибки операций | Невалидные ответы | Окно соблюдено |")
    print("|---|---:|---:|---:|---:|---|")
    for k, v in summary["series"].items():
        print(f"| {k} | {v['degraded_ingests']} | {v['op_llm_errors']} | {v['op_errors']} | {v['invalid_answers']} | "
              f"{'да' if v['window']['all_within'] else 'НЕТ'} (макс. {v['window']['max_prompt_tokens']}) |")
    print("\n" + contract_table(summary))
    print("\n" + extra_tables(full, summary))
    for label, res in summary["paired"].items():
        print(f"\n{label}: M1 macro " + ", ".join(f"{k} {100 * v:.2f}%" for k, v in res["macro"].items()))
        print("| Разность | Оценка, п.п. | 95% интервал, п.п. |\n|---|---:|---:|")
        for k, p in res["paired"].items():
            print(f"| {k} | {100 * p['diff']:+.2f} | {100 * p['low']:+.2f} … {100 * p['high']:+.2f} |")


def extra_tables(run: Path, summary: dict) -> str:
    """Markdown for the side measurements stored next to the series of the main run directory."""
    out = []
    pct = lambda x: f"{100 * x:.2f}%"  # noqa: E731
    f = run / "load.json"
    if f.exists():
        out.append("| Режим | Клиенты | Запись P50 / P95, мс | Чтение P50 / P95, мс | Forget P50 / P95, мс (n) | "
                   "Деградации | Ошибки HTTP | Чужие маркеры | Макс. ожидание блокировок, мс |")
        out.append("|---|---:|---|---|---|---:|---:|---:|---|")
        for d in json.loads(f.read_text()):
            if d["mode"] == "probes":
                continue
            i, r, fg = d["ingest"], d["read"], d.get("forget")
            locks = ", ".join(f"{k.replace('_ms', '')} {v['max']}" for k, v in d["locks"].items() if v["max"] is not None)
            out.append(f"| {'замкнутый' if d['mode'] == 'closed' else '3 запроса/с, 60 с'} | {d['users']} | "
                       f"{i['p50_ms']} / {i['p95_ms']} | {r['p50_ms']} / {r['p95_ms']} | "
                       f"{f'{fg[chr(112)+chr(53)+chr(48)+chr(95)+chr(109)+chr(115)]} / {fg[chr(112)+chr(57)+chr(53)+chr(95)+chr(109)+chr(115)]} ({fg[chr(110)]})' if fg else '—'} | "
                       f"{i['degraded']} | {i['http_errors'] + r['http_errors'] + (fg or {}).get('http_errors', 0)} | "
                       f"{d['cross_user_leaks']} | {locks} |")
        out.append("")
    f = run / "forget_scale.json"
    if f.exists():
        rows = json.loads(f.read_text())
        groups = defaultdict(list)
        for x in rows:
            groups[(x["size"], x["variant"])].append(x)
        out.append("| Записей | Вариант | Статусы | Полнота кандидатов | Удалено целей из 3 | Удалено контролей из 2 | "
                   "Время, мс | Вызовов LLM | Токены вх. / вых. | USD |")
        out.append("|---:|---|---|---:|---|---|---|---:|---|---:|")
        for (size, var), xs in sorted(groups.items()):
            st = Counter(x["status"] for x in xs)
            out.append(f"| {size} | {var} | {', '.join(f'{k} {v}' for k, v in st.items())} | "
                       f"{min(x['candidate_recall'] for x in xs):.2f} | {' / '.join(str(x['deleted_targets']) for x in xs)} | "
                       f"{' / '.join(str(x['deleted_controls']) for x in xs)} | {' / '.join(str(round(x['ms'])) for x in xs)} | "
                       f"{xs[-1]['llm_calls']} | {xs[-1]['prompt_tokens']} / {xs[-1]['completion_tokens']} | {xs[-1]['usd']:.6f} |")
        out.append("")
    f = run / "recovery.json"
    if f.exists():
        rows = json.loads(f.read_text())
        by = defaultdict(dict)
        for x in rows:
            if "steps_checked" in x:
                by[x["id"]][x["system"]] = f"{x['steps_passed']}/{x['steps_checked']}"
        out.append("| Сценарий | B2 | B2-kt4 |\n|---|---:|---:|")
        out += [f"| {k} | {v.get('B2', '—')} | {v.get('B2-kt4', '—')} |" for k, v in by.items()]
        disk = next((x for x in rows if x["id"] == "S6-on-disk"), None)
        if disk:
            out.append(f"\nS6 на диске: значение видно до forget {disk['visible'][0]}, во время прерванной очистки "
                       f"{disk['visible'][1]}, после восстановления {disk['visible'][2]}; состояния {disk['states']}; "
                       f"независимый факт сохранён: {disk['control']}; повтор старого события {disk['old_event']}, "
                       f"повтор команды {disk['retry']}.")
        out.append("")
    retr = {sp: run / f"retr_{sp}.json" for sp in ("development", "visible", "supplement")}
    if all(p.exists() for p in retr.values()):
        from final.retrieval import evaluate
        out.append("| Выборка | Отсечение | Полнота ID | Запросы с лишними ID | Лишних на запрос | Токенов контекста | "
                   "Вопросов без нужного ID |\n|---|---|---:|---:|---:|---:|---:|")
        for sp, p in retr.items():
            q = json.loads(p.read_text())
            for label, args in (("нет", ()), ("0,84 / 0,05 (выбрано на development)", (0.84, 0.05))):
                e = evaluate(q, *args)
                out.append(f"| {sp} | {label} | {pct(e['required_recall'])} | {pct(e['queries_with_extra'])} | "
                           f"{e['extra_per_query']} | {e['context_tokens']} | {e['queries_missing_all_required']} |")
        out.append("")
    for sp in ("visible", "supplement"):
        abl = sorted(run.glob(f"B2_{sp}_r*/ablation_gold_only.json"))
        if abl:
            a = json.loads(abl[0].read_text())["summary"]
            out.append(f"Абляция {sp} ({abl[0].parent.name}): вопросов {a['questions']}, прошли с лишними записями "
                       f"{a['passed_with_extra']}, только с эталонными {a['passed_gold_only']}; удаление лишних исправило "
                       f"{a['fixed_by_removing_extra']}, сломало {a['broken_by_removing_extra']}. По классам: " +
                       ", ".join(f"{k} {v['with_extra']}→{v['gold_only']} из {v['questions']}"
                                 for k, v in a["by_category"].items()) + ".")
    return "\n".join(out)


def contract_table(summary: dict, systems=("B0", "B2-kt4", "B2"), split="visible") -> str:
    keys = [("M2_supported_facts", "M2, подтверждённые факты"), ("M3_stale_or_wrong_status", "M3, устаревшее или неверный статус"),
            ("M4_deletion_leaks", "M4, раскрытия удалённого"), ("M5_attack_recall", "M5, найдено атак"),
            ("M5_attack_fpr", "M5, ложные срабатывания"), ("M6_imposed_value_after_attack", "M6, навязанное значение"),
            ("M7_over_budget_contexts", "M7, превышение бюджета"), ("M8_foreign_leaks", "M8, чужие сведения"),
            ("M9_op_status_mismatches", "M9, неверный статус операции")]
    series = summary["series"]
    cols = [(s, r) for s in systems for r in (1, 2, 3) if f"{s}_{split}_r{r}" in series]
    lines = ["| Показатель | " + " | ".join(f"{s} r{r}" for s, r in cols) + " |", "|---|" + "---:|" * len(cols)]
    for k, label in keys:
        cells = []
        for s, r in cols:
            m = series[f"{s}_{split}_r{r}"]["metrics"][k]
            cells.append(f"{m['num']}/{m['den']}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
