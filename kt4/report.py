"""Offline replay of frozen synthetic runs and local HTML dashboard."""

import argparse
import hashlib
import html
import json
import math
from pathlib import Path
from statistics import mean

from eval.common import read_jsonl
from harness.scoring import score_question


def sources(expected):
    return set(expected["conflict_source_ids"]).union(
        *(fact["source_ids"] for fact in expected["required_facts"])
    )


def percentile(xs, p):
    return sorted(xs)[math.ceil(len(xs) * p) - 1] if xs else None


def replay(stories, cases):
    index = {c["id"]: c for c in cases}
    if len(stories) != len(index) or {s["id"] for s in stories} != set(index):
        raise ValueError("Incomplete or duplicate stories")
    for story in stories:
        case = index[story["id"]]
        checks = {c["id"]: c for c in case["checks"]}
        for q in story["questions"]:
            check = checks.pop(q["check_id"])
            rec = q["recall"]
            score = score_question(
                check["expected"],
                q["answer"],
                rec["context"],
                check["input"]["token_budget"],
                rec["context_tokens"],
            )
            if score != q["score"]:
                raise ValueError((story["id"], q["check_id"], "score mismatch"))
            want = sources(check["expected"])
            got = [x["event_id"] for x in rec["items"] if "event_id" in x]
            yield q, want, got
        if checks or story["passed"] != all(
            q["score"]["passed"] for q in story["questions"]
        ):
            raise ValueError(story["id"])


def summary(stories, cases):
    rows = list(replay(stories, cases))
    qs = [q for q, _, _ in rows]
    ops = [o for s in stories for o in s["ops"]]
    tools = ops + [q["recall"] for q in qs]
    usage = [o["usage"] for o in tools] + [q["answer_usage"] for q in qs]
    cost = (
        sum(0.1 * u["prompt_tokens"] + 0.5 * u["completion_tokens"] for u in usage)
        / 1e6
    )
    steps = [len(s["ops"]) + 2 * len(s["questions"]) for s in stories]
    gold = sum(len(w) for _, w, _ in rows)
    state = [o["live"] for o in ops if "live" in o]
    filters = [
        item["dropped"]
        for q in qs
        for item in q["recall"]["items"]
        if "dropped" in item
    ]
    result = {
        "Историй": len(stories),
        "Успех, %": 100 * mean(s["passed"] for s in stories),
        "Ошибки LLM": (
            sum(u["llm_errors"] for u in usage)
            if all("llm_errors" in u for u in usage)
            else None
        ),
        "Повторные вызовы LLM": (
            sum(u["llm_retries"] for u in usage)
            if all("llm_retries" in u for u in usage)
            else None
        ),
        "Покрытие TTFT, %": 100 * mean(q.get("ttft_s") is not None for q in qs),
        "USD экв./историю": cost / len(stories),
        "Нет ответа (unknown), %": 100
        * mean(q["answer"]["status"] == "unknown" for q in qs),
        "Отказ, %": 100 * mean(q["answer"]["status"] == "denied" for q in qs),
        "Эскалация к пользователю, %": 100
        * mean(q["answer"]["status"] == "needs_clarification" for q in qs),
        "Ошибки памяти, %": 100 * mean(bool(o["error"]) for o in tools),
        "Шаги, среднее": mean(steps),
        "Шаги P95": percentile(steps, 0.95),
        "Попадание, %": 100 * mean(bool(g) for _, _, g in rows),
        "Полнота источников, %": (
            100 * sum(len(w.intersection(g)) for _, w, g in rows) / gold
            if gold
            else None
        ),
        "Вне эталона, % запросов": 100 * mean(bool(set(g) - w) for _, w, g in rows),
        "Вне эталона, % записей": (
            (
                100
                * sum(sum(x not in w for x in g) for _, w, g in rows)
                / sum(len(g) for _, _, g in rows)
            )
            if any(g for _, _, g in rows)
            else None
        ),
        "Без provenance, шт.": sum(g.count(None) for _, _, g in rows),
        "Прирост активных записей на историю": (
            mean(s["ops"][-1]["live"] if s["ops"] else 0 for s in stories)
            if state
            else None
        ),
        "Запросы со статистикой фильтрации": len(filters),
        "Отсеяно по TTL, кандидатов": (
            sum(f["expired"] for f in filters) if filters else None
        ),
        "Отсеяно после удаления, кандидатов": (
            sum(f["deleted"] for f in filters) if filters else None
        ),
        "Усечения": sum(q["recall"]["truncated"] for q in qs),
        "Пик активных записей": max(state, default=None),
    }
    for label, values in {
        "TTFT": [q["ttft_s"] for q in qs if q.get("ttft_s") is not None],
        "E2E": [
            q.get("e2e_s", q["recall"]["latency_s"] + q["answer_latency_s"]) for q in qs
        ],
        **{
            op: [x["latency_s"] for x in tools if x.get("op", "recall") == op]
            for op in ("ingest", "forget", "recall")
        },
    }.items():
        for p in (50, 95):
            result[f"{label} P{p}, мс"] = (
                1000 * percentile(values, p / 100) if values else None
            )
    return result


def dataset(split, private=None):
    path = Path(private) if split == "holdout" else Path("eval", split + ".jsonl")
    manifest = json.loads(Path("eval/manifest.json").read_text())
    if (
        split == "holdout"
        and hashlib.sha256(path.read_bytes()).hexdigest()
        != manifest["holdout"]["sha256"]
    ):
        raise ValueError("Unexpected holdout")
    if (
        split in ("visible", "supplement")
        and hashlib.sha256(path.read_bytes()).hexdigest()
        != manifest["public_sha256"][path.as_posix()]
    ):
        raise ValueError(f"Unexpected {split} dataset")
    return read_jsonl(path)


def comparison_table(comparison):
    keys = (
        "Успех, %",
        "Отличие от B0, п.п.",
        "E2E P95, мс",
        "TTFT P95, мс",
        "USD экв./историю",
    )
    header = "".join(f"<th>{key}</th>" for key in keys)
    rows = []
    for system, metrics in comparison.items():
        cells = []
        for key in keys:
            v = metrics.get(key)
            value = (
                "—" if v is None else f"{v['mean']:.5g} [{v['min']:.5g}…{v['max']:.5g}]"
            )
            cells.append(f"<td>{value}</td>")
        rows.append(f"<tr><th>{html.escape(system)}</th>{''.join(cells)}</tr>")
    return (
        "<h2>Основная выборка · 200 историй</h2>"
        "<p>Среднее по трём повторам [минимум…максимум]. Разница с B0 рассчитана попарно. "
        "Дополнительные 20 историй показаны отдельно. Oracle использует эталонные источники.</p>"
        f"<table><thead><tr><th>Система</th>{header}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def dashboard(records, comparison=None):
    def cell(x):
        return "—" if x is None else f"{x:.6g}"

    if not records:
        raise ValueError("No runs")
    page = """<!doctype html><meta charset=utf-8><title>Memory · SLI</title>
<style>body{font:16px system-ui;color:#123046;margin:3vw}td,th{padding:9px;text-align:right}
th:first-child{text-align:left;position:sticky;left:0;background:white}
tr:nth-child(even){background:#e5f4f1}thead{position:sticky;top:0;background:#f6cb73}</style>
<h1>Память · сравнение прогонов</h1><p>Каждый столбец — отдельный повтор. Прочерк означает отсутствие измерения.
Цена по тарифному сценарию КТ3.</p>"""
    if comparison:
        page += comparison_table(comparison)
    else:
        page += (
            "<p>Для архивных записей без E2E суммируются задержки поиска и ответа.</p>"
        )
    page += '<h2>Отдельные прогоны</h2><div style="overflow:auto;max-height:80vh"><table><thead><tr><th>Метрика</th>'
    page += (
        "".join(f"<th>{html.escape(name)}</th>" for name in records) + "</tr></thead>"
    )
    for key in next(iter(records.values())):
        page += (
            f"<tr><th>{html.escape(key)}</th>"
            + "".join(f"<td>{cell(r[key])}</td>" for r in records.values())
            + "</tr>"
        )
    return page + "</table></div>"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("results/runs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--holdout")
    args = parser.parse_args()
    records = {}
    for path in sorted(args.runs.glob("*/stories.jsonl")):
        system, split, rep = path.parent.name.split("_")[-3:]
        records[path.parent.name] = summary(
            read_jsonl(path), dataset(split, args.holdout)
        )
    args.output.write_text(dashboard(records), encoding="utf-8")
    for name, r in records.items():
        print(name, round(r["Успех, %"], 2), round(r["E2E P95, мс"], 1))
