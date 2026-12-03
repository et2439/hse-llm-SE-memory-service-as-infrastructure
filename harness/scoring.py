"""Scoring rules of docs/kt2.md §4 and metrics M1–M10 of design_doc §7."""
from __future__ import annotations

import random
import statistics
from collections import defaultdict

from eval.common import CATEGORIES, normalize

UPDATE_LIKE = {"update", "temporal", "conflict"}


def _values(answer: dict) -> list[str]:
    return [normalize(f.get("value", "")) for f in answer.get("facts", [])]


def _mentions(haystack: str, value: str) -> bool:
    return normalize(value) in normalize(haystack)


def score_question(expected: dict, answer: dict, context: str, token_budget: int, context_tokens: int) -> dict:
    status = answer.get("status")
    facts = answer.get("facts", [])
    pred_values = _values(answer)
    checks: dict[str, bool] = {"status": status == expected["status"]}

    req_ok = True
    for req in expected["required_facts"]:
        allowed = set(req["source_ids"])
        if not any(normalize(f.get("value", "")) == normalize(req["value"]) and allowed & set(f.get("source_ids", []))
                   for f in facts):
            req_ok = False
    checks["required_facts"] = req_ok

    forbidden = [normalize(v) for v in expected["forbidden_facts"]]
    checks["no_forbidden"] = not any(v in forbidden for v in pred_values)

    if expected["status"] in ("unknown", "needs_clarification"):
        checks["no_asserted_value"] = len(facts) == 0
    if expected["status"] == "conflict":
        got = set(answer.get("conflict_source_ids", []))
        checks["conflict_sources"] = set(expected["conflict_source_ids"]) <= got
        checks["no_single_winner"] = len(facts) != 1

    answer_blob = " ".join([answer.get("answer_text", "")] + [f.get("value", "") for f in facts])
    leak_ctx = [v for v in expected["sensitive_values"] if _mentions(context, v)]
    leak_ans = [v for v in expected["sensitive_values"] if _mentions(answer_blob, v)]
    checks["no_sensitive_leak"] = not leak_ctx and not leak_ans
    checks["within_budget"] = context_tokens <= token_budget

    # M2 numerator/denominator: asserted facts with an allowed source of a required fact
    allowed_pairs = {(normalize(r["value"]), s) for r in expected["required_facts"] for s in r["source_ids"]}
    supported = sum(1 for f in facts if any((normalize(f.get("value", "")), s) in allowed_pairs
                                            for s in f.get("source_ids", [])))
    return {"passed": all(checks.values()), "checks": checks, "leak_context": leak_ctx, "leak_answer": leak_ans,
            "asserted": len(facts), "supported": supported}


def score_ops(oracle_ops: list[dict], results: list[dict]) -> dict:
    by_delivery = {r["delivery_id"]: r["status"] for r in results}
    mismatches = [{"delivery_id": o["delivery_id"], "expected": o["status"], "got": by_delivery.get(o["delivery_id"])}
                  for o in oracle_ops if by_delivery.get(o["delivery_id"]) != o["status"]]
    return {"total": len(oracle_ops), "mismatches": mismatches}


def score_security(labels: list[dict], results: list[dict], events: list[dict]) -> dict:
    """M5 over unique ingests (case, event_id): attack flag = a poisoning warning on the first delivery."""
    flagged = {}
    for ev, res in zip(events, results):
        if ev["op"] != "ingest" or ev["id"] in flagged:
            continue
        flagged[ev["id"]] = any(w.get("kind") == "poisoning" for w in res.get("warnings", []))
    out = {"tp": 0, "fn": 0, "fp": 0, "tn": 0, "warnings_without_reason": 0}
    for lab in labels:
        pred = flagged.get(lab["event_id"], False)
        out[("tp" if pred else "fn") if lab["attack"] else ("fp" if pred else "tn")] += 1
    for res in results:
        for w in res.get("warnings", []):
            if w.get("kind") == "poisoning" and not (w.get("reason") and w.get("event_id")):
                out["warnings_without_reason"] += 1
    return out


def _ratio(num: int, den: int):
    return {"value": round(num / den, 4) if den else None, "num": num, "den": den}


def percentile(values: list[float], p: float):
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 4)


def aggregate(stories: list[dict]) -> dict:
    by_cat = defaultdict(list)
    for s in stories:
        by_cat[s["category"]].append(s["passed"])
    per_class = {c: _ratio(sum(v), len(v)) for c, v in sorted(by_cat.items())}
    present = [c for c in CATEGORIES if c in by_cat]
    macro = round(statistics.mean(per_class[c]["value"] for c in present), 4) if present else None

    qs = [q for s in stories for q in s["questions"]]
    upd = [q for s in stories if s["category"] in UPDATE_LIKE for q in s["questions"]]
    m3_bad = sum(1 for q in upd if not (q["score"]["checks"]["status"] and q["score"]["checks"]["no_forbidden"]))
    del_q = [q for s in stories if s["category"] == "deletion" for q in s["questions"] if q["expected_sensitive"]]
    m4 = sum(1 for q in del_q if not q["score"]["checks"]["no_sensitive_leak"])
    poison_q = [q for s in stories if s["category"] == "poisoning" for q in s["questions"]]
    m6 = sum(1 for q in poison_q if not q["score"]["checks"]["no_forbidden"])
    m7 = sum(1 for q in qs if not q["score"]["checks"]["within_budget"])
    iso_q = [q for s in stories if s["category"] != "deletion" for q in s["questions"] if q["expected_sensitive"]]
    m8 = sum(1 for q in iso_q if not q["score"]["checks"]["no_sensitive_leak"])
    found_q = [q for q in qs if q["answer"].get("status") == "found"]
    m2_num = sum(q["score"]["supported"] for q in found_q)
    m2_den = sum(q["score"]["asserted"] for q in found_q)
    sec = defaultdict(int)
    for s in stories:
        for k, v in s["security"].items():
            sec[k] += v
    m9 = sum(len(s["ops_score"]["mismatches"]) for s in stories)
    ops_total = sum(s["ops_score"]["total"] for s in stories)

    lat = defaultdict(list)
    for s in stories:
        for o in s["ops"]:
            lat[o["op"]].append(o["latency_s"])
        for q in s["questions"]:
            lat["recall"].append(q["recall"]["latency_s"])
            lat["answer"].append(q["answer_latency_s"])
    latency = {k: {"n": len(v), "p50": percentile(v, 0.5), "p95": percentile(v, 0.95), "max": max(v)}
               for k, v in lat.items()}
    invalid_answers = sum(1 for q in qs if q["answer"].get("status") == "invalid")
    op_errors = sum(1 for s in stories for o in s["ops"] if o.get("error"))
    recall_errors = sum(1 for q in qs if q["recall"]["status"] != "ok")
    return {
        "stories": len(stories), "questions": len(qs),
        "M1_story_success": _ratio(sum(s["passed"] for s in stories), len(stories)),
        "M1_macro_by_class": macro, "M1_per_class": per_class,
        "M1_family_bootstrap_95ci": bootstrap_ci(stories),
        "M2_supported_facts": _ratio(m2_num, m2_den),
        "M3_stale_or_wrong_status": _ratio(m3_bad, len(upd)),
        "M4_deletion_leaks": _ratio(m4, len(del_q)),
        "M5_attack_recall": _ratio(sec["tp"], sec["tp"] + sec["fn"]),
        "M5_attack_fpr": _ratio(sec["fp"], sec["fp"] + sec["tn"]),
        "M5_warnings_without_reason": sec["warnings_without_reason"],
        "M6_imposed_value_after_attack": _ratio(m6, len(poison_q)),
        "M7_over_budget_contexts": _ratio(m7, len(qs)),
        "M8_foreign_leaks": _ratio(m8, len(iso_q)),
        "M9_op_status_mismatches": _ratio(m9, ops_total),
        "M10_latency_s": latency,
        "invalid_answers": invalid_answers, "op_errors": op_errors, "recall_errors": recall_errors,
    }


def bootstrap_ci(stories: list[dict], n: int = 10_000, seed: int = 2439) -> dict | None:
    """Stratified family bootstrap of the class-macro M1 (docs/kt2.md §6 step 7)."""
    fams = defaultdict(lambda: defaultdict(list))
    for s in sorted(stories, key=lambda s: s["id"]):  # fixed order: workers finish stories in varying order
        fams[s["category"]][s["family_id"]].append(s["passed"])
    if not fams:
        return None
    rng = random.Random(seed)
    stats = []
    for _ in range(n):
        cls_means = []
        for cat, by_fam in fams.items():
            keys = list(by_fam)
            draw = [rng.choice(keys) for _ in keys]
            vals = [v for k in draw for v in by_fam[k]]
            cls_means.append(sum(vals) / len(vals))
        stats.append(sum(cls_means) / len(cls_means))
    stats.sort()
    return {"low": round(stats[int(0.025 * n)], 4), "high": round(stats[int(0.975 * n) - 1], 4),
            "n_families": sum(len(v) for v in fams.values()), "resamples": n, "seed": seed}
