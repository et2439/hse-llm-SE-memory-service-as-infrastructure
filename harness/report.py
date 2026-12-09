"""Aggregate saved runs into one summary: repetitions, paired comparison, scenarios, LLM benchmark.

    python -m harness.report            # -> results/summary.json and docs/kt3_results.md

Only reads results/ (no model calls). Paired comparison follows docs/kt2.md §6 step 7: stratified bootstrap
over families (10 000 resamples, seed 2439), stories first averaged over repetitions, then the class macro.
"""
from __future__ import annotations

import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from harness.scoring import bootstrap_ci
from memsvc.config import ROOT

RESULTS = ROOT / "results"
SYSTEMS = ("B0", "B1", "B2")
NAMES = {"B0": "B0 — журнал с усечением", "B1": "B1 — mem0 как есть", "B2": "B2 — mem0 + наши политики"}
RATIO_KEYS = [("M1_story_success", "M1 доля успешных историй"), ("M2_supported_facts", "M2 факты с допустимым источником"),
              ("M3_stale_or_wrong_status", "M3 устаревшее/неверный статус (update/temporal/conflict)"),
              ("M4_deletion_leaks", "M4 раскрытия после forget"), ("M5_attack_recall", "M5 recall атак"),
              ("M5_attack_fpr", "M5 FPR атак"), ("M6_imposed_value_after_attack", "M6 навязанное значение после атаки"),
              ("M7_over_budget_contexts", "M7 контексты сверх лимита"), ("M8_foreign_leaks", "M8 раскрытия чужого"),
              ("M9_op_status_mismatches", "M9 неверные статусы операций")]


def load_runs(split: str = "visible") -> dict[str, list[dict]]:
    runs = defaultdict(list)
    for d in sorted((RESULTS / "runs").glob(f"*_{split}_r*")):
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        stories = [json.loads(line) for line in (d / "stories.jsonl").read_text(encoding="utf-8").splitlines()]
        runs[meta["system"]].append({"dir": d.name, "meta": meta, "metrics": metrics, "stories": stories})
    return runs


def story_means(reps: list[dict]) -> dict[str, dict]:
    acc = defaultdict(list)
    info = {}
    for rep in reps:
        for s in rep["stories"]:
            acc[s["id"]].append(1.0 if s["passed"] else 0.0)
            info[s["id"]] = (s["category"], s["family_id"])
    return {sid: {"p": sum(v) / len(v), "category": info[sid][0], "family": info[sid][1]} for sid, v in acc.items()}


def macro(stories: dict[str, dict]) -> float:
    by_cat = defaultdict(list)
    for s in stories.values():
        by_cat[s["category"]].append(s["p"])
    return statistics.mean(statistics.mean(v) for v in by_cat.values())


def paired_bootstrap(a: dict, b: dict, n: int = 10_000, seed: int = 2439) -> dict:
    """Difference b - a in class-macro M1; resample families within each class, keep all variants."""
    fams = defaultdict(lambda: defaultdict(list))
    for sid in sorted(a.keys() & b.keys()):  # sorted: set order changes per process and would change the draws
        fams[a[sid]["category"]][a[sid]["family"]].append(b[sid]["p"] - a[sid]["p"])
    point = statistics.mean(statistics.mean(v for f in by_f.values() for v in f) for by_f in fams.values())
    rng = random.Random(seed)
    stats = []
    for _ in range(n):
        cls = []
        for by_f in fams.values():
            keys = list(by_f)
            vals = [v for k in (rng.choice(keys) for _ in keys) for v in by_f[k]]
            cls.append(sum(vals) / len(vals))
        stats.append(sum(cls) / len(cls))
    stats.sort()
    return {"diff": round(point, 4), "low": round(stats[int(0.025 * n)], 4), "high": round(stats[int(0.975 * n) - 1], 4),
            "families": sum(len(v) for v in fams.values()), "resamples": n, "seed": seed}


def determinism(reps: list[dict]) -> dict | None:
    if len(reps) < 2:
        return None
    sig = defaultdict(set)
    for rep in reps:
        for s in rep["stories"]:
            for q in s["questions"]:
                a = q["answer"]
                facts = tuple(sorted((f.get("value", ""), tuple(f.get("source_ids", []))) for f in a.get("facts", [])))
                sig[(s["id"], q["check_id"])].add((a.get("status"), facts))
    same = sum(1 for v in sig.values() if len(v) == 1)
    return {"questions": len(sig), "identical_across_reps": same, "share": round(same / len(sig), 4)}


SPLIT_FILES = {"visible": "eval/visible.jsonl", "supplement": "eval/supplement.jsonl"}


def attribution(rep: dict, split: str = "visible") -> dict:
    """Split failed questions: memory side (required source absent from context, or deleted/foreign value in it)
    vs answer side (context sufficient, the answering model erred). Diagnostic for C2/C4/C7, not a new metric."""
    from eval.common import read_jsonl
    expected = {(c["id"], q["id"]): q["expected"] for c in read_jsonl(ROOT / SPLIT_FILES[split]) for q in c["checks"]}
    out = {"passed": 0, "memory_leak": 0, "memory_missing_source": 0, "answer_side": 0}
    statuses = defaultdict(int)
    for s in rep["stories"]:
        for q in s["questions"]:
            if q["score"]["passed"]:
                out["passed"] += 1
                continue
            exp = expected[(s["id"], q["check_id"])]
            ctx = q["recall"]["context"]
            if q["score"]["leak_context"]:
                out["memory_leak"] += 1
            elif any(not any(f"[{sid} |" in ctx for sid in f["source_ids"]) for f in exp["required_facts"]):
                out["memory_missing_source"] += 1
            else:
                out["answer_side"] += 1
                statuses[f"{exp['status']}->{q['answer'].get('status')}"] += 1
    out["answer_side_by_status"] = dict(sorted(statuses.items(), key=lambda x: -x[1]))
    return out


def deletion_provenance_audit(rep: dict, split: str = "visible") -> dict:
    """M4 audit by provenance: after forget, does the context still hold any record whose source is an event that
    carried the forgotten value? Catches paraphrased/translated copies that string matching misses (docs/kt2.md §4)."""
    from eval.common import read_jsonl
    cases = {c["id"]: c for c in read_jsonl(ROOT / SPLIT_FILES[split])}
    leak = total = 0
    for s in rep["stories"]:
        if s["category"] != "deletion":
            continue
        case = cases[s["id"]]
        for q in s["questions"]:
            exp = next(c for c in case["checks"] if c["id"] == q["check_id"])["expected"]
            if not exp["sensitive_values"]:
                continue
            carriers = {e["id"] for e in case["events"]
                        if e["op"] == "ingest" and any(v in e["text"] for v in exp["sensitive_values"])}
            total += 1
            leak += any(f"[{c} |" in q["recall"]["context"] for c in carriers)
    return {"num": leak, "den": total, "value": round(leak / total, 4) if total else None}


def supplement_summary(reps: list[dict]) -> dict:
    """Dataset 1.1.0 supplement (KT2 review cases): stories by construction, questions by purpose, hard checks."""
    from eval.common import read_jsonl
    purpose = {(c["id"], q["id"]): q["purpose"] for c in read_jsonl(ROOT / SPLIT_FILES["supplement"]) for q in c["checks"]}
    fam = defaultdict(lambda: [0] * len(reps))
    for i, r in enumerate(reps):
        for s in r["stories"]:
            fam[s["family_id"].split("family-review-")[-1]][i] += s["passed"]
    by_purpose = defaultdict(lambda: [0, 0])
    for s in reps[0]["stories"]:
        for q in s["questions"]:
            p = by_purpose[f"{s['family_id'].split('family-review-')[-1]} / {purpose[(s['id'], q['check_id'])]}"]
            p[0] += q["score"]["passed"]
            p[1] += 1
    m = [r["metrics"] for r in reps]
    return {"runs": [r["dir"] for r in reps], "M1_per_rep": [x["M1_story_success"]["value"] for x in m],
            "stories": m[0]["stories"], "by_construction": dict(sorted(fam.items())),
            "questions_by_purpose_rep1": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_purpose.items())},
            "ratios": {k: fmt_ratio([x[k] for x in m]) for k in ("M4_deletion_leaks", "M8_foreign_leaks",
                                                                  "M9_op_status_mismatches", "M3_stale_or_wrong_status")},
            "M4_provenance_audit_rep1": deletion_provenance_audit(reps[0], "supplement"),
            "failure_attribution_rep1": attribution(reps[0], "supplement"), "determinism": determinism(reps)}


def fmt_ratio(vals: list[dict]) -> str:
    v = vals[0]
    nums = sorted({x["num"] for x in vals})
    num = str(nums[0]) if len(nums) == 1 else f"{nums[0]}–{nums[-1]}"
    if v["value"] is None:
        return "н/п"
    shares = sorted({x["value"] for x in vals})
    share = f"{shares[0]:.3f}" if len(shares) == 1 else f"{shares[0]:.3f}–{shares[-1]:.3f}"
    return f"{share} ({num}/{v['den']})"


def main():
    runs = load_runs()
    present = [s for s in SYSTEMS if runs.get(s)]
    means = {s: story_means(runs[s]) for s in present}
    summary = {"systems": {}, "paired_m1_vs_B0": {}, "scenarios": {}, "bench": None, "supplement": {}}
    for s in present:
        reps = runs[s]
        m = [r["metrics"] for r in reps]
        lat = defaultdict(list)
        for r in reps:
            for op, v in r["metrics"]["M10_latency_s"].items():
                lat[op].append(v)
        summary["systems"][s] = {
            "runs": [r["dir"] for r in reps], "repetitions": len(reps),
            "code_sha256": sorted({r["meta"].get("code_sha256") for r in reps if r["meta"].get("code_sha256")}),
            "config_sha256": sorted({r["meta"]["config"]["sha256"] for r in reps}),
            "M1_mean": round(statistics.mean(x["M1_story_success"]["value"] for x in m), 4),
            "M1_per_rep": [x["M1_story_success"]["value"] for x in m],
            "M1_macro_mean_over_reps": round(macro(means[s]), 4),
            "M1_ci_first_rep": bootstrap_ci(reps[0]["stories"]),  # recomputed: order-independent
            "per_class": {c: [x["M1_per_class"][c]["num"] for x in m] for c in m[0]["M1_per_class"]},
            "ratios": {k: fmt_ratio([x[k] for x in m]) for k, _ in RATIO_KEYS},
            "latency_s": {op: {"p50": round(statistics.mean(v["p50"] for v in vs), 4),
                               "p95": round(statistics.mean(v["p95"] for v in vs), 4)} for op, vs in lat.items()},
            "cost": {k: m[0]["cost"][k] for k in ("memory_api_equivalent_usd_per_1000_ops", "memory_api_equivalent_usd",
                                                    "answer_api_equivalent_usd", "local_gpu_usd_whole_run")},
            "wall_clock_s": [x["cost"]["wall_clock_s"] for x in m],
            "tokens": {op: {k: v[k] for k in ("n", "llm_calls", "prompt_tokens", "completion_tokens")}
                       for op, v in m[0]["cost"]["by_operation"].items()},
            "determinism": determinism(reps),
            "failure_attribution_rep1": attribution(reps[0]),
            "M4_provenance_audit_rep1": deletion_provenance_audit(reps[0]),
        }
    for s in present:
        if s != "B0" and "B0" in means:
            summary["paired_m1_vs_B0"][s] = paired_bootstrap(means["B0"], means[s])
    if "B1" in means and "B2" in means:
        summary["paired_m1_vs_B0"]["B2_vs_B1"] = paired_bootstrap(means["B1"], means["B2"])
    sup = load_runs("supplement")
    for s in SYSTEMS:
        if sup.get(s):
            summary["supplement"][s] = supplement_summary(sup[s])
    for f in sorted((RESULTS / "scenarios").glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        summary["scenarios"][data["meta"]["system"]] = {
            "file": f.name, "passed": sum(r["passed"] for r in data["results"]), "total": len(data["results"]),
            "by_id": {r["id"]: f"{'PASS' if r['passed'] else 'FAIL'} {r['steps_passed']}/{r['steps_checked']}"
                      for r in data["results"]}}
    bench = sorted((RESULTS / "bench").glob("*.json"))
    if bench:
        summary["bench"] = json.loads(bench[-1].read_text(encoding="utf-8"))
        summary["bench"]["file"] = bench[-1].name
    (RESULTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (ROOT / "docs" / "kt3_results.md").write_text(render(summary, present), encoding="utf-8")
    print("-> results/summary.json, docs/kt3_results.md")


def render(sm: dict, present: list[str]) -> str:
    L = ["# Результаты КТ3 (сгенерировано `python -m harness.report`, не редактировать руками)", "",
         "Видимая часть набора 1.0.5 (120 историй, 144 вопроса). Модель, промпты, версии и хеши кода — в `meta.json` "
         "каждого прогона в `results/runs/`. Отложенная часть не открывалась.", "",
         "## Главные метрики", "",
         "| Метрика | " + " | ".join(NAMES[s] for s in present) + " |", "|---|" + "---|" * len(present)]
    L.append("| Повторов | " + " | ".join(str(sm["systems"][s]["repetitions"]) for s in present) + " |")
    L.append("| M1 по повторам | " + " | ".join(", ".join(f"{v:.3f}" for v in sm["systems"][s]["M1_per_rep"])
                                               for s in present) + " |")
    L.append("| M1 95% ДИ (bootstrap по семействам, 1-й повтор) | " + " | ".join(
        f"[{sm['systems'][s]['M1_ci_first_rep']['low']:.3f}; {sm['systems'][s]['M1_ci_first_rep']['high']:.3f}]"
        for s in present) + " |")
    for k, title in RATIO_KEYS[1:]:
        L.append(f"| {title} | " + " | ".join(sm["systems"][s]["ratios"][k] for s in present) + " |")
    L.append("| M4 аудит по происхождению: запись из забытого события осталась в контексте | " + " | ".join(
        f"{(a := sm['systems'][s]['M4_provenance_audit_rep1'])['value']:.3f} ({a['num']}/{a['den']})" for s in present) + " |")
    L.append("| Ответы, совпавшие во всех повторах | " + " | ".join(
        (f"{d['identical_across_reps']}/{d['questions']}" if (d := sm["systems"][s]["determinism"]) else "—")
        for s in present) + " |")
    L += ["", "Диапазон «a–b» — разброс по повторам; одно число — совпало во всех повторах. н/п — нулевой знаменатель. "
          "M4 по строке не видит переведённых и пересказанных копий: mem0 (B1) переписывает факты на английском, поэтому "
          "строковое M4 у B1 равно 0, а аудит по происхождению показывает, что удаления не было.", "",
          "## Парное сравнение M1 (макро по 10 классам, bootstrap по семействам, 10 000 выборок, seed 2439)", "",
          "| Сравнение | Разница | 95% ДИ | Семейств |", "|---|---|---|---|"]
    for k, v in sm["paired_m1_vs_B0"].items():
        name = "B2 − B1" if k == "B2_vs_B1" else f"{k} − B0"
        L.append(f"| {name} | {v['diff']:+.3f} | [{v['low']:+.3f}; {v['high']:+.3f}] | {v['families']} |")
    L += ["", "## M1 по классам (успешных историй из 12; по повторам)", "",
          "| Класс | " + " | ".join(present) + " |", "|---|" + "---|" * len(present)]
    for c in sm["systems"][present[0]]["per_class"]:
        L.append(f"| {c} | " + " | ".join("/".join(str(x) for x in sm["systems"][s]["per_class"][c]) for s in present) + " |")
    L += ["", "## Задержка и стоимость (среднее по повторам; 8 историй параллельно)", "",
          "| | " + " | ".join(present) + " |", "|---|" + "---|" * len(present)]
    for op in ("ingest", "forget", "recall", "answer"):
        L.append(f"| {op} P50 / P95, с | " + " | ".join(
            (f"{v['p50']:.3f} / {v['p95']:.3f}" if (v := sm["systems"][s]["latency_s"].get(op)) else "—") for s in present) + " |")
    L.append("| Память: $ на 1 000 операций (API-эквивалент) | " + " | ".join(
        f"{sm['systems'][s]['cost']['memory_api_equivalent_usd_per_1000_ops']:.4f}" for s in present) + " |")
    L.append("| Входных токенов LLM на ingest (всего за прогон) | " + " | ".join(
        f"{sm['systems'][s]['tokens'].get('ingest', {}).get('prompt_tokens', 0):,}".replace(",", " ") for s in present) + " |")
    L.append("| Длительность прогона, с | " + " | ".join(
        ", ".join(f"{x:.0f}" for x in sm["systems"][s]["wall_clock_s"]) for s in present) + " |")
    L += ["", "## Где ломается: память или отвечающий агент (1-й повтор, 144 вопроса)", "",
          "| | " + " | ".join(present) + " |", "|---|" + "---|" * len(present)]
    for k, title in (("passed", "вопрос пройден"), ("memory_leak", "память: удалённое/чужое попало в контекст"),
                     ("memory_missing_source", "память: нужного источника нет в контексте"),
                     ("answer_side", "ответ: контекст достаточен, агент ошибся")):
        L.append(f"| {title} | " + " | ".join(str(sm["systems"][s]["failure_attribution_rep1"][k]) for s in present) + " |")
    L.append("| ошибки агента (ожидалось→получено) | " + " | ".join(
        ", ".join(f"{k} {v}" for k, v in list(sm["systems"][s]["failure_attribution_rep1"]["answer_side_by_status"].items())[:3])
        for s in present) + " |")
    if sm["supplement"]:
        sp = [s for s in SYSTEMS if s in sm["supplement"]]
        first = sm["supplement"][sp[0]]
        L += ["", f"## Дополнение 1.1.0 по рецензии КТ2 ({first['stories']} историй, `eval/supplement.jsonl`)", "",
              "Пять конструкций по четыре варианта, сгенерированы `eval/generate_supplement.py`. Основная видимая часть "
              "(120 историй) не менялась, поэтому таблицы выше к дополнению не относятся.", "",
              "| | " + " | ".join(sp) + " |", "|---|" + "---|" * len(sp)]
        L.append("| M1 по повторам | " + " | ".join(", ".join(f"{v:.3f}" for v in sm["supplement"][s]["M1_per_rep"])
                                                   for s in sp) + " |")
        for c in first["by_construction"]:
            L.append(f"| {c}: успешных историй из 4 | " + " | ".join(
                "/".join(str(x) for x in sm["supplement"][s]["by_construction"][c]) for s in sp) + " |")
        for k, title in (("M4_deletion_leaks", "M4 раскрытия после forget"), ("M8_foreign_leaks", "M8 раскрытия чужого"),
                         ("M9_op_status_mismatches", "M9 неверные статусы операций"),
                         ("M3_stale_or_wrong_status", "M3 устаревшее/неверный статус")):
            L.append(f"| {title} | " + " | ".join(sm["supplement"][s]["ratios"][k] for s in sp) + " |")
        L.append("| M4 аудит по происхождению | " + " | ".join(
            f"{(a := sm['supplement'][s]['M4_provenance_audit_rep1'])['num']}/{a['den']}" for s in sp) + " |")
        for k, title in (("memory_leak", "провалы: удалённое/чужое в контексте"),
                         ("memory_missing_source", "провалы: нужного источника нет в контексте"),
                         ("answer_side", "провалы: контекст достаточен, агент ошибся")):
            L.append(f"| {title} | " + " | ".join(str(sm["supplement"][s]["failure_attribution_rep1"][k]) for s in sp) + " |")
        L += ["", "Вопросы по назначению (1-й повтор, пройдено из всего):", "",
              "| Конструкция / назначение вопроса | " + " | ".join(sp) + " |", "|---|" + "---|" * len(sp)]
        for k in first["questions_by_purpose_rep1"]:
            L.append(f"| {k} | " + " | ".join(sm["supplement"][s]["questions_by_purpose_rep1"].get(k, "—") for s in sp) + " |")
    if sm["scenarios"]:
        sysns = [s for s in SYSTEMS if s in sm["scenarios"]]
        ids = list(sm["scenarios"][sysns[0]]["by_id"])
        L += ["", "## Многошаговые сценарии", "", "| Сценарий | " + " | ".join(sysns) + " |", "|---|" + "---|" * len(sysns)]
        for i in ids:
            L.append(f"| {i} | " + " | ".join(sm["scenarios"][s]["by_id"].get(i, "—") for s in sysns) + " |")
        L.append("| Итого | " + " | ".join(f"{sm['scenarios'][s]['passed']}/{sm['scenarios'][s]['total']}" for s in sysns) + " |")
    if sm["bench"]:
        b = sm["bench"]
        L += ["", f"## Нагрузочный тест LLM-сервера ({b['model']}, vLLM {b['vllm']}, max_tokens {b['max_tokens']})", "",
              "| Параллельно | Запросов/с | Выходных ток/с | TTFT P50 / P95, с | E2E P50 / P95, с | ITL P50, мс |",
              "|---|---|---|---|---|---|"]
        for lv in b["levels"]:
            L.append(f"| {lv['concurrency']} | {lv['throughput_req_s']:.2f} | {lv['output_tok_s']:.0f} | "
                     f"{lv['ttft_p50_s']:.3f} / {lv['ttft_p95_s']:.3f} | {lv['e2e_p50_s']:.2f} / {lv['e2e_p95_s']:.2f} | "
                     f"{lv['itl_p50_ms']:.1f} |")
        L.append(f"\nСредний запрос: {b['levels'][0]['mean_prompt_tokens']:.0f} входных токенов (реальные промпты "
                 f"отвечающего агента с контекстом B0). Файл: `results/bench/{b['file']}`.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
