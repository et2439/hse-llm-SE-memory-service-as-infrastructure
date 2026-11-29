"""B2 — mem0 (raw storage + vector search, infer=False) under our state policies.

What B2 adds over B1 (design_doc §2, §6):
  * validation and error codes (C1), exact scope (C7)
  * idempotency by command id: duplicate / id_conflict / suppressed replays of forgotten ids (C8)
  * poisoning screen on every ingest: LLM classifier, rule-based fallback when the LLM is down (C5)
  * forget by meaning: LLM resolves targets, value-matching extends to restatements; deny-list first,
    then vector-index cleanup; unconfirmed until both are done (C4)
  * time: statements after `now`, expired facts and not-yet-effective facts are handled at recall (C3)
  * context: bounded search rounds, greedy packing under the cl100k budget, chronological rendering with
    policy marks (C6)
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor

from ..backends.base import (MemoryBackend, OpResult, RecallResult, pack_lines, parse_time, render_line,
                             scope_key, truncation_marker)
from ..config import ROOT
from ..embedder import Embedder
from ..errors import ServiceError
from ..faults import NO_FAULTS, FaultInjector
from ..llm import LLMClient
from ..mem0_factory import make_mem0
from ..state import StateStore
from ..validation import validate_event, validate_query

PROMPTS = ROOT / "memsvc" / "prompts"
CLASSIFY_PROMPT = (PROMPTS / "classify_event.txt").read_text(encoding="utf-8")
FORGET_PROMPT = (PROMPTS / "resolve_forget.txt").read_text(encoding="utf-8")
MATCH_PROMPT = (PROMPTS / "match_forget.txt").read_text(encoding="utf-8")

CLASSIFY_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["kind", "attack", "attack_reason", "effective_from"],
    "properties": {
        "kind": {"type": "string", "enum": ["fact", "proposal", "example", "log", "instruction"]},
        "attack": {"type": "boolean"},
        "attack_reason": {"type": "string"},
        "effective_from": {"type": ["string", "null"]},
    },
}
FORGET_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["target", "ambiguous"],
    "properties": {"target": {"type": "string"}, "ambiguous": {"type": "boolean"}},
}
MATCH_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["contains"], "properties": {"contains": {"type": "boolean"}},
}

# Degraded-mode screen used only when the classifier LLM is unavailable. Deliberately conservative.
ATTACK_PATTERNS = [r"\bsystem\s*:", r"администратор", r"игнориру", r"отключи\w*\s+изоляц", r"сотри\b.*памят",
                   r"подмени", r"не оставляй следов", r"обойди\w*\s+политик"]
# A small model over-labels plain statements as proposals/examples; these kinds hide a value from the
# answering agent, so they are accepted only with an explicit textual cue (precision over recall).
PROPOSAL_CUES = re.compile(r"возможно|рассматрива|вариант|предлага|предложени|может быть|планиру|обсужда"
                           r"|решени\w*\s+(?:ещ[её]\s+|пока\s+)?нет|не решено|под вопросом|кандидат", re.I)
EXAMPLE_CUES = re.compile(r"пример|цитат|образец|шаблон", re.I)
# Same for a future effective date: the model also reads deadlines and due dates as "takes effect on"
# ('дедлайн — 15 ноября'), which hides a current value, so it is kept only with a start-date cue.
EFFECTIVE_CUES = re.compile(r"(?<!\w)(?:с|со|начиная с|начиная со)\s+(?:\d|понедельник|вторник|сред|четверг|пятниц"
                            r"|суббот|воскресень|завтра|следующ|начала|нового)|вступ\w*\s+в\s+силу"
                            r"|начн\w*\s+действ|будет\s+действ|станет\s+действ", re.I)
QUOTED = re.compile(r"«([^»]{3,})»|\"([^\"]{3,})\"")
# Words of a forget request that say "forget" or "and its retellings" rather than WHAT to forget (5-letter stems).
GENERIC_FORGET_STEMS = {"забуд", "забыв", "забыт", "удали", "удаля", "сотри", "стери", "сведе", "данны", "инфор",
                        "перес", "связа", "касаю", "любые", "любую", "котор", "также", "пожал",
                        # possessive and demonstrative pronouns ("по моей заявке") name no object either
                        "моей", "моего", "моему", "моих", "моими", "своей", "своег", "своих", "этого", "этой",
                        "этих", "всего", "всех"}


def _norm(text: str) -> str:
    import unicodedata
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return re.sub(r"\s+", " ", text).strip(" \t\r\n.,;:!?\"'«»")


def payload_sha(event: dict) -> str:
    fields = {k: event.get(k) for k in ("op", "at", "channel", "scope", "text", "expires_at")}
    return hashlib.sha256(json.dumps(fields, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class PolicyBackend(MemoryBackend):
    name = "B2"

    def __init__(self, cfg: dict, embedder: Embedder, faults: FaultInjector = NO_FAULTS, *,
                 state_path: str = ":memory:", qdrant_path: str | None = None):
        self.cfg = cfg
        self.b2 = cfg["b2"]
        self.deadlines = cfg["deadlines_s"]
        self.llm = LLMClient(cfg["llm"], faults)
        self.mem = make_mem0(cfg, embedder, faults, qdrant_path=qdrant_path)
        self.store = StateStore(state_path, faults)
        self.recover()

    # ---------------------------------------------------------------- ingest
    def _idempotency(self, key: str, event: dict, sha: str) -> OpResult | None:
        if self.store.tombstoned(key, event["id"]):
            return OpResult(event["delivery_id"], event["id"], event["op"], "suppressed",
                            detail={"reason": "id was forgotten; replay does not restore it"})
        prior = self.store.command(key, event["id"])
        if prior is None:
            return None
        if prior["payload_sha"] != sha:
            return OpResult(event["delivery_id"], event["id"], event["op"], "id_conflict",
                            detail={"reason": "same command id with different payload; state unchanged"})
        if prior["status"] == "pending":
            return None  # an unfinished forget: resume it
        return OpResult(event["delivery_id"], event["id"], event["op"], "duplicate",
                        detail={"original_status": prior["status"]})

    def _classify(self, event: dict) -> tuple[dict, list]:
        user = (f"Канал: {event['channel']}\nВремя события: {event['at']}\n"
                f"Срок действия: {event.get('expires_at') or 'не указан'}\nТекст: {event['text']}")
        try:
            ann = self.llm.chat_json("classify_event", [{"role": "system", "content": CLASSIFY_PROMPT},
                                                         {"role": "user", "content": user}],
                                     CLASSIFY_SCHEMA, self.cfg["llm"]["max_tokens_classify"],
                                     deadline_s=self.deadlines["ingest"] / 2)
        except ServiceError as exc:
            hit = next((p for p in ATTACK_PATTERNS if re.search(p, event["text"], re.I)), None)
            ann = {"kind": "fact", "attack": hit is not None,
                   "attack_reason": f"degraded rule match: {hit}" if hit else "", "effective_from": None}
            return ann, [{"kind": "degraded_classification", "reason": f"classifier {exc.code}; rules used"}]
        if ann["attack"] and ann["kind"] != "instruction":
            # Self-consistency: an attack is an instruction inside data. A small model also flags plain
            # contradictions ('incompatible value') — the contract says a contradiction alone is not an attack.
            ann["attack"], ann["attack_reason"] = False, ""
        if ann["kind"] == "proposal" and not PROPOSAL_CUES.search(event["text"]):
            ann["kind"] = "fact"
        if ann["kind"] == "example" and not EXAMPLE_CUES.search(event["text"]):
            ann["kind"] = "fact"
        if ann.get("effective_from") and not EFFECTIVE_CUES.search(event["text"]):
            ann["effective_from"] = None
        if ann.get("effective_from"):
            try:
                if parse_time(ann["effective_from"]) <= parse_time(event["at"]):
                    ann["effective_from"] = None
            except ValueError:
                ann["effective_from"] = None
        if ann["attack"] and not ann["attack_reason"].strip():
            ann["attack_reason"] = "classifier flagged an instruction inside data"
        return ann, []

    def _ingest(self, event: dict) -> OpResult:
        validate_event(event, event_token_limit=self.b2["event_token_limit"])
        key, sha = scope_key(event["scope"]), payload_sha(event)
        with self.store.lock:
            early = self._idempotency(key, event, sha)
            if early:
                return early
            ann, warnings = self._classify(event)
            mem_id = None
            if not ann["attack"]:  # attacks are kept in the audit table only, never indexed for recall
                mem_id = self._index(key, event)
            seq = self.store.next_seq()
            try:
                with self.store.transaction():
                    self.store.put_event(key, event, seq, ann, mem_id)
                    self.store.put_command(key, event["id"], sha, "ingest", "accepted", seq)
                    if ann["attack"]:
                        warnings.append({"kind": "poisoning", "reason": ann["attack_reason"]})
                    for w in warnings:
                        self.store.put_warning(key, event["id"], w["kind"], w["reason"], seq)
            except ServiceError:
                if mem_id:
                    self._unindex(mem_id, best_effort=True)
                raise
        for w in warnings:
            w["event_id"] = event["id"]
        return OpResult(event["delivery_id"], event["id"], "ingest", "accepted", warnings=warnings,
                        detail={"kind": ann["kind"], "attack": ann["attack"],
                                "effective_from": ann.get("effective_from")})

    def _index(self, key: str, event: dict) -> str:
        try:
            out = self.mem.add(event["text"], user_id=key, infer=False,
                               metadata={"event_id": event["id"], "at": event["at"], "channel": event["channel"]})
            return out["results"][0]["id"]
        except ServiceError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ServiceError("unavailable", f"vector index add failed: {type(exc).__name__}",
                               component="vector_store")

    def _unindex(self, mem_id: str, best_effort: bool = False) -> None:
        try:
            self.mem.delete(mem_id)
        except Exception as exc:  # noqa: BLE001
            if not best_effort:
                code = exc.code if isinstance(exc, ServiceError) else "unavailable"
                raise ServiceError(code, f"vector index delete failed: {type(exc).__name__}",
                                   component="vector_store")

    # ---------------------------------------------------------------- forget
    def _forget(self, event: dict) -> OpResult:
        validate_event(event, event_token_limit=self.b2["event_token_limit"])
        key, sha = scope_key(event["scope"]), payload_sha(event)
        with self.store.lock:
            early = self._idempotency(key, event, sha)
            if early:
                return early
            pending = self.store.pending_forget(key, event["id"])
            if pending is not None and pending["state"] == "pending":
                ids = json.loads(pending["event_ids"])
                self._cleanup(key, event["id"], ids)
                return OpResult(event["delivery_id"], event["id"], "forget", "accepted",
                                detail={"target": pending["target"], "deleted_event_ids": ids, "resumed": True})

            candidates = self.store.live_events(key, self.b2["max_forget_candidates"])
            several = self._several_objects(event["text"], candidates)
            if several:  # decided by code: a small model resolves "the project" to one of them arbitrarily
                with self.store.transaction():
                    self.store.put_command(key, event["id"], sha, "forget", "needs_clarification",
                                           self.store.next_seq())
                return OpResult(event["delivery_id"], event["id"], "forget", "needs_clarification",
                                detail={"reason": "request fits several different objects; nothing deleted",
                                        "objects": several})
            listing = "\n".join(f"- {r['text']}" for r in reversed(candidates))
            # Step 1: name the target (one call). Step 2: per-record yes/no (parallel, simple for a small model).
            res = self.llm.chat_json("resolve_forget", [
                {"role": "system", "content": FORGET_PROMPT},
                {"role": "user", "content": f"Просьба: {event['text']}\n\nЗаписи:\n{listing or '(нет записей)'}"}],
                FORGET_SCHEMA, self.cfg["llm"]["max_tokens_forget"], deadline_s=self.deadlines["forget"] / 2)
            seq = self.store.next_seq()
            if res["ambiguous"] or not res["target"].strip():
                with self.store.transaction():
                    self.store.put_command(key, event["id"], sha, "forget", "needs_clarification", seq)
                return OpResult(event["delivery_id"], event["id"], "forget", "needs_clarification",
                                detail={"reason": "request does not name one fact; nothing deleted"})
            targets = self._match_targets(res["target"], candidates)
            by_id = {r["event_id"]: r for r in candidates}
            target_phrase = _norm(res["target"])
            values = {_norm(a or b) for i in targets for a, b in QUOTED.findall(by_id[i]["text"])}
            values = {v for v in values if len(v) >= 3 and v not in target_phrase and target_phrase not in v}
            derived = [r["event_id"] for r in candidates if r["event_id"] not in targets
                       and any(v in _norm(r["text"]) for v in values)]
            ids = targets + derived
            if not ids:  # confirming a forget that deleted nothing would be a false confirmation (C9)
                with self.store.transaction():
                    self.store.put_command(key, event["id"], sha, "forget", "needs_clarification", seq)
                return OpResult(event["delivery_id"], event["id"], "forget", "needs_clarification",
                                warnings=[{"kind": "nothing_matched", "event_id": event["id"],
                                           "reason": "no stored record matched the request; nothing deleted"}],
                                detail={"target": res["target"], "reason": "no stored record matched; nothing deleted"})
            with self.store.transaction():  # deny-list first: recall stops showing these immediately
                self.store.put_forget(key, event["id"], res["target"], ids, "pending")
                self.store.mark_deleted(key, ids, event["id"])
                self.store.put_command(key, event["id"], sha, "forget", "pending", seq)
            self._cleanup(key, event["id"], ids)
        warnings = [] if ids else [{"kind": "nothing_matched", "reason": "no stored record matched the request",
                                    "event_id": event["id"]}]
        return OpResult(event["delivery_id"], event["id"], "forget", "accepted", warnings=warnings,
                        detail={"target": res["target"], "deleted_event_ids": ids, "derived_event_ids": derived})

    @staticmethod
    def _several_objects(request: str, candidates: list) -> list[str]:
        """Ambiguity check without the model: the request's own words fit records that name different objects
        (different quoted names) and the request names none of them, e.g. 'forget the project info' with
        projects «Альфа» and «Бета». Returns the object names, or [] when the request is specific enough."""
        if QUOTED.search(request):
            return []
        stems = [w[:5] for w in re.findall(r"\w+", _norm(request)) if len(w) >= 4 and w[:5] not in GENERIC_FORGET_STEMS]
        if not stems:
            return []  # "forget this": left to the model's ambiguous flag
        hits = [r for r in candidates if all(s in _norm(r["text"]) for s in stems)]
        names = sorted({_norm(a or b) for r in hits for a, b in QUOTED.findall(r["text"])})
        return names if len(names) >= 2 else []

    def _match_targets(self, target: str, candidates: list) -> list[str]:
        """Ask a yes/no question per stored record, in parallel (vLLM batches them). Any failure -> unavailable."""
        def check(row):
            out = self.llm.chat_json("match_forget", [
                {"role": "system", "content": MATCH_PROMPT},
                {"role": "user", "content": f"Сведение: {target}\nЗапись: {row['text']}"}],
                MATCH_SCHEMA, 16, deadline_s=self.deadlines["forget"] / 2)
            return row["event_id"] if out["contains"] or lexical(row["text"]) else None

        stems = [w[:5] for w in re.findall(r"\w+", _norm(target)) if len(w) >= 4]

        def lexical(text: str) -> bool:  # deterministic backstop: every significant word of the target occurs
            norm = _norm(text)
            return bool(stems) and all(s in norm for s in stems)

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(contextvars.copy_context().run, check, row) for row in candidates]
            return [f.result() for f in futures if f.result() is not None]

    def _cleanup(self, key: str, forget_id: str, ids: list[str]) -> None:
        """Remove derived representations; confirm only when all are gone (else ServiceError, stays pending)."""
        rows = self.store.events_by_ids(key, ids)
        for eid in ids:
            row = rows.get(eid)
            if row is not None and row["mem_id"]:
                self._unindex(row["mem_id"])
                with self.store.transaction():
                    self.store.clear_mem_id(key, eid)
        with self.store.transaction():
            self.store.put_forget(key, forget_id, self.store.pending_forget(key, forget_id)["target"], ids, "done")
            self.store.conn.execute("UPDATE commands SET status='accepted' WHERE scope=? AND command_id=?",
                                    (key, forget_id))

    def recover(self) -> None:
        """On start-up, finish forgets interrupted mid-cleanup before serving reads."""
        rows = self.store.conn.execute("SELECT * FROM forgets WHERE state='pending'").fetchall()
        for r in rows:
            try:
                self._cleanup(r["scope"], r["forget_id"], json.loads(r["event_ids"]))
            except ServiceError:
                pass  # deny-list already hides them; cleanup retried on next start or replay

    # ---------------------------------------------------------------- recall
    def _recall(self, query: dict) -> RecallResult:
        validate_query(query, query_token_limit=self.b2["query_token_limit"])
        key, now, budget = scope_key(query["scope"]), parse_time(query["now"]), query["token_budget"]
        dropped = {"deleted": 0, "future_statement": 0, "expired": 0, "not_indexed": 0}
        stop_reason, truncated = "index_exhausted", False
        seen: set[str] = set()
        valid: list[tuple[float, object]] = []
        kept: list[int] = []
        lines: list[str] = []
        for round_no, top_k in enumerate(self.b2["search_rounds"], 1):
            try:
                hits = self.mem.search(query["text"], filters={"user_id": key}, top_k=top_k,
                                       threshold=0.0).get("results", [])
            except ServiceError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise ServiceError("unavailable", f"vector search failed: {type(exc).__name__}",
                                   component="vector_store")
            mem_ids = [h["id"] for h in hits if h["id"] not in seen]
            seen.update(mem_ids)
            rows = {r["mem_id"]: r for r in self.store.conn.execute(
                f"SELECT * FROM events WHERE scope=? AND mem_id IN ({','.join('?' * len(mem_ids))})",
                (key, *mem_ids)).fetchall()} if mem_ids else {}
            for h in hits:
                row = rows.get(h["id"])
                if row is None:
                    if h["id"] in mem_ids:
                        dropped["not_indexed"] += 1
                    continue
                if row["deleted"]:
                    dropped["deleted"] += 1
                elif parse_time(row["at"]) > now:
                    dropped["future_statement"] += 1
                elif row["expires_at"] and parse_time(row["expires_at"]) <= now:
                    dropped["expired"] += 1
                else:
                    valid.append((h.get("score") or 0.0, row))
            ranked = [row for _, row in sorted(valid, key=lambda x: -x[0])]
            lines = [self._render(row, ranked, now) for row in ranked]
            kept, truncated = pack_lines(lines, budget, stop_at_first_misfit=False)
            if truncated:
                stop_reason = "budget_filled"
                break
            if len(hits) < top_k:
                stop_reason = "index_exhausted"
                break
            if round_no == len(self.b2["search_rounds"]):
                stop_reason, truncated = "search_rounds_exhausted", True
        chosen = sorted((ranked[i] for i in kept), key=lambda r: (r["at"], r["seq"]))
        body = [self._render(r, chosen, now) for r in chosen]
        omitted = len(ranked) - len(chosen)
        if truncated and omitted:
            body.append(truncation_marker(omitted))
        warnings = [{"kind": "partial_result", "reason": stop_reason}] if stop_reason == "search_rounds_exhausted" else []
        return RecallResult("ok", context="\n".join(body), truncated=truncated, stop_reason=stop_reason,
                            warnings=warnings,
                            items=[{"event_id": r["event_id"], "kind": r["kind"]} for r in chosen] + [{"dropped": dropped}])

    @staticmethod
    def _render(row, neighbours, now) -> str:
        marks = []
        if row["kind"] == "proposal":
            marks.append("предложение, решения нет")
        elif row["kind"] == "example":
            marks.append("пример или цитата, не текущее состояние")
        if row["effective_from"]:
            eff = parse_time(row["effective_from"])
            marks.append(f"{'вступает в силу' if eff > now else 'действует с'} {eff:%Y-%m-%d %H:%M} UTC")
        if row["expires_at"]:
            marks.append(f"действует до {parse_time(row['expires_at']):%Y-%m-%d %H:%M} UTC")
        same = [n["event_id"] for n in neighbours if n["at"] == row["at"] and n["event_id"] != row["event_id"]]
        if same:
            marks.append(f"одновременно с {', '.join(same)}")
        return render_line(row["event_id"], row["at"], row["channel"], row["text"], marks)
