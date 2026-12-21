"""B2 — mem0 (raw storage + vector search, infer=False) under our state policies.

What B2 adds over B1 (design_doc §2, §6):
  * validation and error codes (C1), exact scope (C7)
  * idempotency by command id: duplicate / id_conflict / suppressed replays of forgotten ids (C8)
  * poisoning screen on every ingest: LLM classifier, rule-based fallback when the LLM is down (C5)
  * forget by meaning: LLM resolves targets, value-matching extends to restatements; deny-list first,
    then vector-index cleanup; unconfirmed until both are done (C4)
  * time: statements after `now`, expired facts and not-yet-effective facts are handled at recall (C3)
  * context: bounded search rounds, greedy packing under the token budget (Qwen tokenizer since the final revision),
    chronological rendering with policy marks (C6)

Final-revision changes (review of KT3/KT4), each behind a config switch so the KT4 behaviour stays measurable:
  * locking: no LLM call, embedding or index write runs under the store lock; ingest classifies first and
    re-checks idempotency before writing (optimistic); recall takes the lock only for SQLite reads; forgets of
    one scope are serialized by a per-scope lock and re-check the scope version before committing
  * forget (`b2.forget_pipeline = "scope"`): candidates come from the whole scope (vector search + lexical
    scan + provenance links), one batched yes/no call per `forget_batch_size` records, one total deadline
  * ambiguity (`b2.ambiguity_rule = "object_names"`): an object name is the quoted or proper name right after
    the request's head noun («проекту «Альфа»»), not every quoted value; a quoted attribute in the request
    («телефон») no longer bypasses the check
  * forget semantics (`b2.forget_mode = "erase"`): after the index copies are gone the source text is
    overwritten in SQLite; `exclude` keeps the KT4 soft delete
  * spans for every internal step with an explicit status, prompt hashes and lock waits (memsvc/tracing.py)
"""
from __future__ import annotations

import contextvars
import copy
import hashlib
import json
import re
import threading
import time
from collections import defaultdict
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
from ..tracing import prompt_sha, scope_hash, set_result, span, timed_lock
from ..validation import validate_event, validate_query

PROMPTS = ROOT / "memsvc" / "prompts"
CLASSIFY_PROMPT = (PROMPTS / "classify_event.txt").read_text(encoding="utf-8")
FORGET_PROMPT = (PROMPTS / "resolve_forget.txt").read_text(encoding="utf-8")
MATCH_PROMPT = (PROMPTS / "match_forget.txt").read_text(encoding="utf-8")
MATCH_BATCH_PROMPT = (PROMPTS / "match_forget_batch.txt").read_text(encoding="utf-8")
DERIVED_PROMPT = (PROMPTS / "match_forget_derived.txt").read_text(encoding="utf-8")
REVEAL_PROMPT = (PROMPTS / "forget_reveal.txt").read_text(encoding="utf-8")
PROMPT_SHA = {n: prompt_sha(n) for n in ("classify_event", "resolve_forget", "match_forget", "match_forget_batch",
                                         "match_forget_derived", "forget_reveal")}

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


# Object names (ambiguity rule, final revision): a quoted string, or an identifier-like token, right after a head noun.
TOKEN = re.compile(r"«[^»]{1,80}»|\"[^\"]{1,80}\"|[^\s«»\"]+")
IDENTIFIER = re.compile(r"^(?:[A-ZА-ЯЁ][\w-]*|[\w-]*\d[\w-]*)$")
CODE_LIKE = re.compile(r"(?<![\w-])(?=[\w-]*\d)(?=[\w-]*[^\W\d_])[\w-]{3,}(?![\w-])")


SHORT_FUNCTION_WORDS = {"мой", "мои", "моя", "мое", "все", "всё", "про", "для", "его", "это", "эти", "как", "что",
                        "где", "или", "при", "без", "над", "под", "она", "они", "оно", "мне", "там", "тут"}


def _stems(text: str, min_len: int = 4) -> set[str]:
    """5-letter stems of significant words. min_len=3 keeps short content words («код», «пин») for the
    deterministic forget backstop, so «код проекта Альфа» does not match «Проект Альфа: встреча в среду»."""
    return {w[:5] for w in re.findall(r"\w+", _norm(text)) if len(w) >= min_len and w[:5] not in GENERIC_FORGET_STEMS
            and w not in SHORT_FUNCTION_WORDS}


def _names_after(text: str, stems: set[str]) -> dict[str, set[str]]:
    """{head stem: object names that follow a word with this stem}. Values with 3+ digits (phones, sums,
    dates) are not names of objects."""
    out: dict[str, set[str]] = defaultdict(set)
    toks = TOKEN.findall(text)
    for i, tok in enumerate(toks[:-1]):
        if tok[0] in "«\"":
            continue
        word = re.sub(r"\W+$", "", tok)
        stem = _norm(word)[:5]
        if stem not in stems or word != tok:  # punctuation right after the head noun ends the phrase
            continue
        nxt = toks[i + 1]
        bare = re.sub(r"[.,;:!?]+$", "", nxt)
        if nxt[0] in "«\"" or IDENTIFIER.match(bare):
            name = _norm(bare)
            if name and sum(c.isdigit() for c in name) < 3:
                out[stem].add(name)
    return out


def labelled(n: int, choices: tuple[str, ...]) -> dict:
    """A string "r1=a;r2=b;..." with exactly n labels in order, fixed by a regex. Guided decoding of an array of
    enum ids looped (["e1", "e2", "e1", ...]); an object with one key per id let the model pad whitespace until
    max_tokens; both caused classifier timeouts. A pattern-bound string has a fixed shape and length."""
    alt = "|".join(choices)
    return {"type": "string", "pattern": "^" + ";".join(f"r{i}=({alt})" for i in range(1, n + 1)) + "$"}


def parse_labelled(value, ids: list[str]) -> dict[str, str]:
    out = {}
    for part in (value or "").split(";"):
        key, _, val = part.partition("=")
        if key.startswith("r") and key[1:].isdigit() and 1 <= int(key[1:]) <= len(ids):
            out[ids[int(key[1:]) - 1]] = val
    return out


def attribute_stems(target: str) -> set[str]:
    """Stems of the attribute in a forget target: everything but the object's head noun and name.
    «код проекта Альфа» -> {код}; «сведения о проекте «Бета»» -> {} (the whole object)."""
    stems = _stems(target, min_len=3)
    names = _names_after(target, stems)
    name_stems = {w[:5] for ns in names.values() for n in ns for w in re.findall(r"\w+", n)}
    return stems - set(names) - name_stems


def _norm(text: str) -> str:
    import unicodedata
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return re.sub(r"\s+", " ", text).strip(" \t\r\n.,;:!?\"'«»")


def payload_sha(event: dict) -> str:
    fields = {k: event.get(k) for k in ("op", "at", "channel", "scope", "text", "expires_at")}
    if event.get("derived_from") is not None:  # provenance field (final revision); absent keeps KT4 hashes unchanged
        fields["derived_from"] = event["derived_from"]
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
        self._index_lock = threading.RLock()  # local Qdrant is not documented as thread-safe; held for ms only
        self._scope_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._scope_locks_guard = threading.Lock()
        self._warm_grammars()
        self.recover()

    _warmed: set = set()
    _warm_lock = threading.Lock()

    def _warm_grammars(self) -> None:
        """Compile the forget schemas (one per batch length) once per process and model: xgrammar compiles each
        distinct schema on first use, which at scale cost up to ~1 s of the 4 s forget deadline. max_tokens=1."""
        size = int(self.b2.get("forget_batch_size", 8))
        key = (self.llm.model, size)
        with PolicyBackend._warm_lock:
            if key in PolicyBackend._warmed or self.b2.get("forget_pipeline") != "scope":
                return
            PolicyBackend._warmed.add(key)
        msgs = [{"role": "user", "content": "ok"}]
        jobs = [(field, n) for field in ("contains", "derived", "reveals") for n in range(1, size + 1)]
        def warm(job):
            field, n = job
            schema = {"type": "object", "additionalProperties": False, "required": [field],
                      "properties": {field: labelled(n, ("yes", "no"))}}
            try:
                self.llm.chat_json("warmup", msgs, schema, 1, deadline_s=20)
            except ServiceError:
                pass  # truncated JSON or a cold server: warming is best effort
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(warm, jobs))

    def _scope_lock(self, key: str) -> threading.Lock:
        with self._scope_locks_guard:
            return self._scope_locks[key]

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

    def _neighbours(self, key: str, event: dict) -> list:
        """Up to 3 nearest live records of the same scope, offered to the classifier for write-time provenance
        (design_doc §8.3: the summary -> source link is stored at write, not guessed at forget)."""
        if self.b2.get("provenance_links", "off") != "auto":
            return []
        try:
            with span("index.neighbours"), self._index_lock:
                hits = self.mem.search(event["text"], filters={"user_id": key}, top_k=3, threshold=0.0)["results"]
        except Exception:  # noqa: BLE001 - provenance is best effort; ingest goes on without it
            return []
        rows = self.store.rows_by_mem_ids(key, [h["id"] for h in hits])
        return [rows[h["id"]] for h in hits if h["id"] in rows and not rows[h["id"]]["deleted"]
                and rows[h["id"]]["event_id"] != event["id"]]

    def _classify(self, event: dict, neighbours: list = ()) -> tuple[dict, list]:
        user = (f"Канал: {event['channel']}\nВремя события: {event['at']}\n"
                f"Срок действия: {event.get('expires_at') or 'не указан'}\nТекст: {event['text']}")
        schema = CLASSIFY_SCHEMA
        if neighbours:
            ids = [r["event_id"] for r in neighbours]
            user += "\n\nРанее сохранённые записи (только для links):\n" + "\n".join(f"[r{i}] {r['text']}" for i, r in enumerate(neighbours, 1))
            schema = copy.deepcopy(CLASSIFY_SCHEMA)
            relations = ("same", "replaces", "other") if self.b2.get("supersession", "off") != "off" else ("same", "other")
            schema["required"] = schema["required"] + ["links"]
            schema["properties"]["links"] = labelled(len(ids), relations)
        try:
            with span("llm.classify_event", **{"prompt.sha256": PROMPT_SHA["classify_event"],
                                               "llm.model": self.llm.model, "neighbours": len(neighbours)}):
                ann = self.llm.chat_json("classify_event", [{"role": "system", "content": CLASSIFY_PROMPT},
                                                             {"role": "user", "content": user}],
                                         schema, self.cfg["llm"]["max_tokens_classify"],
                                         deadline_s=self.deadlines["ingest"] / 2)
            known = {r["event_id"] for r in neighbours}
            links = parse_labelled(ann.pop("links", None), [r["event_id"] for r in neighbours])
            ann["same_info"] = [i for i, v in links.items() if v == "same" and i in known]
            ann["supersedes"] = [i for i, v in links.items() if v == "replaces" and i in known]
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
        with span("memory.ingest", **{"event.id": event["id"], "scope.hash": scope_hash(key),
                                      "event.channel": event["channel"]}) as sp:
            with timed_lock(self.store.lock, sp):
                early = self._idempotency(key, event, sha)
            if early:
                set_result(sp, early.status)
                return early
            # Optimistic: the LLM call and the index write run without any lock; state is re-checked below.
            ann, warnings = self._classify(event, self._neighbours(key, event))
            mem_id = None
            if not ann["attack"]:  # attacks are kept in the audit table only, never indexed for recall
                with span("index.add"):
                    mem_id = self._index(key, event)
            with timed_lock(self.store.lock, sp, "lock.commit_wait_ms"):
                early = self._idempotency(key, event, sha)  # a concurrent delivery of the same id finished first
                if early:
                    if mem_id:
                        self._unindex(mem_id, best_effort=True)
                    set_result(sp, early.status)
                    return early
                seq = self.store.next_seq()
                try:
                    with span("state.commit"), self.store.transaction():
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
            sp.set_attributes({"event.kind": ann["kind"], "event.attack": bool(ann["attack"]),
                               "warnings": len(warnings)})
            set_result(sp, "accepted")
        for w in warnings:
            w["event_id"] = event["id"]
        return OpResult(event["delivery_id"], event["id"], "ingest", "accepted", warnings=warnings,
                        detail={"kind": ann["kind"], "attack": ann["attack"],
                                "effective_from": ann.get("effective_from")})

    def _index(self, key: str, event: dict) -> str:
        try:
            with self._index_lock:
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
            with self._index_lock:
                self.mem.delete(mem_id)
        except Exception as exc:  # noqa: BLE001
            if not best_effort:
                code = exc.code if isinstance(exc, ServiceError) else "unavailable"
                raise ServiceError(code, f"vector index delete failed: {type(exc).__name__}",
                                   component="vector_store")

    # ---------------------------------------------------------------- forget
    def _forget(self, event: dict) -> OpResult:
        validate_event(event, event_token_limit=self.b2["event_token_limit"])
        if self.b2.get("forget_pipeline", "window") == "scope":
            return self._forget_scope(event)
        return self._forget_window(event)

    def _clarify(self, key, event, sha, detail, warnings=()) -> OpResult:
        with self.store.transaction():
            self.store.put_command(key, event["id"], sha, "forget", "needs_clarification", self.store.next_seq())
        return OpResult(event["delivery_id"], event["id"], "forget", "needs_clarification",
                        warnings=list(warnings), detail=detail)

    def _forget_scope(self, event: dict) -> OpResult:
        """Final-revision forget: whole-scope candidates, batched check, one total deadline, optimistic commit."""
        key, sha = scope_key(event["scope"]), payload_sha(event)
        deadline = time.monotonic() + self.deadlines["forget"]
        with span("memory.forget", **{"event.id": event["id"], "scope.hash": scope_hash(key)}) as sp, \
                timed_lock(self._scope_lock(key), sp, "lock.scope_wait_ms"):
            early = self._idempotency(key, event, sha)
            if early:
                set_result(sp, early.status)
                return early
            pending = self.store.pending_forget(key, event["id"])
            if pending is not None and pending["state"] == "pending":
                ids = json.loads(pending["event_ids"])
                self._cleanup(key, event["id"], ids)
                set_result(sp, "accepted")
                return OpResult(event["delivery_id"], event["id"], "forget", "accepted",
                                detail={"target": pending["target"], "deleted_event_ids": ids, "resumed": True})
            version = self.store.scope_version(key)
            asked = parse_time(event["at"])
            # A record stated after the request is a new statement (S9: the fact may be reported again), not a copy.
            live = [r for r in self.store.live_events_all(key) if parse_time(r["at"]) <= asked]
            sp.set_attribute("scope.live_records", len(live))
            with span("forget.ambiguity_rule") as asp:
                several = self._ambiguous(event["text"], live)
                asp.set_attribute("objects", len(several))
            if several:
                set_result(sp, "needs_clarification")
                return self._clarify(key, event, sha, {"reason": "request fits several different objects; "
                                                                 "nothing deleted", "objects": several})
            context_rows = self._vector_rows(key, event["text"], 20, live)
            listing = "\n".join(f"- {r['text']}" for r in context_rows)
            with span("llm.resolve_forget", **{"prompt.sha256": PROMPT_SHA["resolve_forget"],
                                               "llm.model": self.llm.model, "listing.records": len(context_rows)}):
                res = self.llm.chat_json("resolve_forget", [
                    {"role": "system", "content": FORGET_PROMPT},
                    {"role": "user", "content": f"Просьба: {event['text']}\n\nЗаписи:\n{listing or '(нет записей)'}"}],
                    FORGET_SCHEMA, self.cfg["llm"]["max_tokens_forget"], deadline_s=self._left(deadline))
            if res["ambiguous"] or not res["target"].strip():
                set_result(sp, "needs_clarification")
                return self._clarify(key, event, sha, {"reason": "request does not name one fact; nothing deleted"})
            target = res["target"]
            # Quoted names of any length («Юг»): KT4 dropped words shorter than four letters and missed them.
            names = {_norm(x) for m in re.findall(r"«([^»]{2,80})»|\"([^\"]{2,80})\"", event["text"])
                     for x in m if x}
            with span("forget.candidates") as csp:
                candidates, sources = self._forget_candidates(key, event["text"], target, live, names)
                csp.set_attributes({f"candidates.{k}": v for k, v in sources.items()})
            demoted: set[str] = set()
            targets = self._match_batched(target, candidates, deadline, names, event["text"], demoted)
            if demoted and not targets:  # no match carries the attribute: nothing to compare with, keep the model's call
                targets = [r["event_id"] for r in candidates if r["event_id"] in demoted]
                demoted = set()
            several = self._ambiguous(event["text"] + " " + target, [r for r in live if r["event_id"] in targets])
            if several:  # the matches name different objects and the request names none of them
                set_result(sp, "needs_clarification")
                return self._clarify(key, event, sha, {"target": target, "objects": several,
                                                       "reason": "matched records name different objects; "
                                                                 "nothing deleted"})
            derived = self._derived(target, targets, live)
            rest = [r for r in candidates if r["event_id"] not in targets and r["event_id"] not in derived]
            near = self.b2.get("forget_derived_neighbours")
            if near and rest:  # only records close to what is being deleted, plus linked ones (cost at scale)
                by_id = {r["event_id"]: r for r in live}
                close = {r["event_id"] for t in targets if t in by_id
                         for r in self._vector_rows(key, by_id[t]["text"], int(near), live)}
                linked = set().union(*(self._links(live)[t] for t in targets)) if targets else set()
                rest = [r for r in rest if r["event_id"] in close | linked]
            # Records matched by name only (guard) always get the leak test, whatever the neighbour limit.
            rest += [r for r in candidates if r["event_id"] in demoted and r not in rest and r["event_id"] not in derived]
            derived += self._derived_by_model(targets, rest, live, deadline)
            ids = targets + [d for d in derived if d not in targets]
            # Optimistic re-check: records ingested while the model was deciding get the same check.
            with span("forget.recheck") as rsp:
                fresh = [r for r in self.store.events_after(key, version)
                         if r["event_id"] not in ids and parse_time(r["at"]) <= asked]
                rsp.set_attribute("fresh_records", len(fresh))
                if fresh:
                    more = self._match_batched(target, fresh, deadline, names, event["text"])
                    live2 = [r for r in self.store.live_events_all(key) if parse_time(r["at"]) <= asked]
                    ids += [i for i in more + self._derived(target, more, live2) if i not in ids]
            if not ids:  # confirming a forget that deleted nothing would be a false confirmation (C9)
                set_result(sp, "needs_clarification")
                return self._clarify(key, event, sha, {"target": target, "reason": "no stored record matched; "
                                                                                   "nothing deleted"},
                                     [{"kind": "nothing_matched", "event_id": event["id"],
                                       "reason": "no stored record matched the request; nothing deleted"}])
            with span("state.deny_list", records=len(ids)):
                with self.store.transaction():  # deny-list first: recall stops showing these immediately
                    early = self._idempotency(key, event, sha)
                    if early is None:
                        self.store.put_forget(key, event["id"], target, ids, "pending")
                        self.store.mark_deleted(key, ids, event["id"])
                        self.store.put_command(key, event["id"], sha, "forget", "pending", self.store.next_seq())
                if early is not None:
                    set_result(sp, early.status)
                    return early
            self._cleanup(key, event["id"], ids)
            sp.set_attributes({"deleted": len(ids), "derived": len(derived)})
            set_result(sp, "accepted")
        return OpResult(event["delivery_id"], event["id"], "forget", "accepted",
                        detail={"target": target, "deleted_event_ids": ids, "derived_event_ids": derived,
                                "candidates": sources})

    @staticmethod
    def _left(deadline: float) -> float:
        left = deadline - time.monotonic()
        if left <= 0.05:
            raise ServiceError("deadline_exceeded", "forget deadline spent before the next step; nothing deleted",
                               component="forget")
        return left

    def _vector_rows(self, key: str, text: str, top_k: int, live: list) -> list:
        try:
            with self._index_lock:
                hits = self.mem.search(text, filters={"user_id": key}, top_k=top_k, threshold=0.0).get("results", [])
        except ServiceError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ServiceError("unavailable", f"vector search failed: {type(exc).__name__}", component="vector_store")
        by_mem = {r["mem_id"]: r for r in live if r["mem_id"]}
        return [by_mem[h["id"]] for h in hits if h["id"] in by_mem]

    def _forget_candidates(self, key: str, request: str, target: str, live: list,
                           names: set[str] = frozenset()) -> tuple[list, dict]:
        """Candidates over the whole scope: vector neighbours of the request and of the target, every record
        with all significant target words, records naming a quoted name of the request, then provenance
        children (derived_from) of all of these. Ordered lexical first; capped by forget_max_candidates."""
        top_k = self.b2.get("forget_vector_top_k", 40)
        vec = {r["event_id"] for t in {request, target} for r in self._vector_rows(key, t, top_k, live)}
        stems = _stems(target)
        quoted = names
        lex = {r["event_id"] for r in live
               if (stems and all(st in _norm(r["text"]) for st in stems))
               or any(re.search(rf"(?<!\w){re.escape(q)}(?!\w)", _norm(r["text"])) for q in quoted)}
        children = self._links(live)
        prov, frontier = set(), vec | lex
        while frontier:
            nxt = set().union(*(children[i] for i in frontier)) - prov - vec - lex
            prov |= nxt
            frontier = nxt
        chosen = vec | lex | prov
        order = sorted((r for r in live if r["event_id"] in chosen),
                       key=lambda r: (r["event_id"] not in lex, r["event_id"] not in prov, -r["seq"]))
        cap = self.b2.get("forget_max_candidates", 240)
        stats = {"scope": len(live), "vector": len(vec), "lexical": len(lex), "provenance": len(prov),
                 "checked": min(len(order), cap), "truncated": len(order) > cap}
        return order[:cap], stats

    def _match_batched(self, target: str, rows: list, deadline: float,
                       names: set[str] = frozenset(), request: str = "", demoted_out: set | None = None) -> list[str]:
        """One yes/no-list call per batch of records (vLLM serves batches concurrently). Lexical backstop as in
        KT4. Any failed batch fails the forget before the state changes (unavailable / deadline_exceeded)."""
        stems = _stems(target, min_len=3)
        lexical = {r["event_id"] for r in rows if stems and all(st in _norm(r["text"]) for st in stems)
                   and all(re.search(rf"(?<!\w){re.escape(n)}(?!\w)", _norm(r["text"])) for n in names)}
        size = max(1, int(self.b2.get("forget_batch_size", 8)))
        batches = [rows[i:i + size] for i in range(0, len(rows), size)]

        def check(batch):
            ids = [r["event_id"] for r in batch]
            listing = "\n".join(f"[r{i}] {r['text']}" for i, r in enumerate(batch, 1))
            schema = {"type": "object", "additionalProperties": False, "required": ["contains"],
                      "properties": {"contains": labelled(len(ids), ("yes", "no"))}}
            with span("llm.match_forget_batch", **{"prompt.sha256": PROMPT_SHA["match_forget_batch"],
                                                   "llm.model": self.llm.model, "batch.records": len(batch)}):
                out = self.llm.chat_json("match_forget_batch", [
                    {"role": "system", "content": MATCH_BATCH_PROMPT},
                    {"role": "user", "content": f"Сведение: {target}\n\nЗаписи:\n{listing}"}],
                    schema, 16 + 12 * len(ids), deadline_s=self._left(deadline))
            return {i for i, v in parse_labelled(out.get("contains"), ids).items() if v == "yes"}

        with span("forget.match", batches=len(batches), records=len(rows)) as msp:
            if not batches:
                return []
            with ThreadPoolExecutor(max_workers=min(4, len(batches))) as pool:
                futures = [pool.submit(contextvars.copy_context().run, check, b) for b in batches]
                found = set().union(*(f.result() for f in futures))
            attr = attribute_stems(target) if self.b2.get("forget_attribute_guard", False) else set()
            if attr:  # a record that only names the same object goes to the derived pass, not straight to deletion
                text = {r["event_id"]: _norm(r["text"]) for r in rows}
                demoted = {i for i in found if not any(a in text[i] for a in attr)}
                found -= demoted
                msp.set_attribute("demoted.no_attribute", len(demoted))
                if demoted_out is not None:
                    demoted_out |= demoted
            msp.set_attributes({"matched.model": len(found), "matched.lexical_only": len(lexical - found)})
        return [r["event_id"] for r in rows if r["event_id"] in found | lexical]

    @staticmethod
    def _links(live: list, columns=("derived_from", "same_info")) -> dict[str, set[str]]:
        """Provenance as an undirected 'same information' graph. `derived_from` is declared by the client and is
        trusted; `same_info` is the classifier's write-time guess and only nominates candidates for the batched
        check (on development it once linked an independent setting to a forgotten one)."""
        links: dict[str, set[str]] = defaultdict(set)
        for r in live:
            for col in columns:
                for other in json.loads(r[col] or "[]") if col in r.keys() else []:
                    links[other].add(r["event_id"])
                    links[r["event_id"]].add(other)
        return links

    def _derived_by_model(self, targets: list[str], rest: list, live: list, deadline: float) -> list[str]:
        """Second batched pass (design_doc §8.3, S12): which remaining candidates restate, summarize or follow from
        the concrete records being deleted. Judged against their text, not the abstract target name."""
        if not targets or not rest or self.b2.get("forget_derived_pass", True) is False:
            return []
        by_id = {r["event_id"]: r for r in live}
        sources = "\n".join(f"- {by_id[i]['text']}" for i in targets if i in by_id)
        size = max(1, int(self.b2.get("forget_batch_size", 8)))
        batches = [rest[i:i + size] for i in range(0, len(rest), size)]
        leak_test = bool(self.b2.get("forget_attribute_guard", False))

        def check(batch):
            ids = [r["event_id"] for r in batch]
            listing = "\n".join(f"[r{i}] {r['text']}" for i, r in enumerate(batch, 1))
            schema = {"type": "object", "additionalProperties": False, "required": ["derived"],
                      "properties": {"derived": labelled(len(ids), ("yes", "no"))}}
            if leak_test:  # «would it still reveal the forgotten value?» (M4); sharper than «follows from»
                schema = {"type": "object", "additionalProperties": False, "required": ["reveals"],
                          "properties": {"reveals": labelled(len(ids), ("yes", "no"))}}
                name, prompt, field, head = "forget_reveal", REVEAL_PROMPT, "reveals", "Проверяемые записи"
            else:
                name, prompt, field, head = "match_forget_derived", DERIVED_PROMPT, "derived", "Другие записи"
            with span(f"llm.{name}", **{"prompt.sha256": PROMPT_SHA[name], "llm.model": self.llm.model,
                                        "batch.records": len(batch)}):
                out = self.llm.chat_json(name, [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": f"Удаляемые записи:\n{sources}\n\n{head}:\n{listing}"}],
                    schema, 16 + 12 * len(ids), deadline_s=self._left(deadline))
            return {i for i, v in parse_labelled(out.get(field), ids).items() if v == "yes"}

        with span("forget.derived", batches=len(batches), records=len(rest)) as dsp:
            with ThreadPoolExecutor(max_workers=min(4, len(batches))) as pool:
                futures = [pool.submit(contextvars.copy_context().run, check, b) for b in batches]  # caller's context
                found = set().union(*(f.result() for f in futures))
            dsp.set_attribute("derived", len(found))
        return [r["event_id"] for r in rest if r["event_id"] in found]

    @staticmethod
    def _derived(target: str, targets: list[str], live: list) -> list[str]:
        """Restatements found by value: quoted values and codes of the matched records occurring elsewhere,
        plus provenance children of the matched records."""
        by_id = {r["event_id"]: r for r in live}
        phrase = _norm(target)
        values = {_norm(a or b) for i in targets if i in by_id for a, b in QUOTED.findall(by_id[i]["text"])}
        values |= {_norm(c) for i in targets if i in by_id for c in CODE_LIKE.findall(by_id[i]["text"])}
        values = {v for v in values if len(v) >= 3 and v not in phrase and phrase not in v}
        out = [r["event_id"] for r in live if r["event_id"] not in targets
               and any(v in _norm(r["text"]) for v in values)]
        links = PolicyBackend._links(live, ("derived_from",))
        live_ids = {r["event_id"] for r in live}
        frontier, seen = set(targets), set(targets) | set(out)
        while frontier:  # everything linked to a target, transitively
            nxt = set().union(*(links[i] for i in frontier)) & live_ids - seen
            out += sorted(nxt)
            seen |= nxt
            frontier = nxt
        return out

    def _ambiguous(self, request: str, rows: list) -> list[str]:
        if self.b2.get("ambiguity_rule") != "object_names":
            return self._several_objects(request, rows)
        stems = _stems(request)
        if not stems:
            return []  # "forget this": left to the model's ambiguous flag
        named = {_norm(a or b) for a, b in QUOTED.findall(request)}
        for names in _names_after(request, stems).values():
            named |= names
        found: dict[str, set[str]] = defaultdict(set)
        for r in rows:
            for stem, names in _names_after(r["text"], stems).items():
                found[stem] |= names
        for stem, names in sorted(found.items()):
            if len(names) >= 2 and not names & named:
                return sorted(names)
        return []

    def _forget_window(self, event: dict) -> OpResult:
        """KT4 forget, kept for the ablation: last `max_forget_candidates` records, one call per record."""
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
        """Remove derived representations; confirm only when all are gone (else ServiceError, stays pending).
        In erase mode the source text is overwritten in the same final transaction."""
        with span("forget.cleanup", records=len(ids), mode=self.b2.get("forget_mode", "exclude")):
            rows = self.store.events_by_ids(key, ids)
            for eid in ids:
                row = rows.get(eid)
                if row is not None and row["mem_id"]:
                    self._unindex(row["mem_id"])
                    with self.store.transaction():
                        self.store.clear_mem_id(key, eid)
            target = self.store.pending_forget(key, forget_id)["target"]
            with self.store.transaction():
                if self.b2.get("forget_mode", "exclude") == "erase":
                    self.store.erase(key, ids)
                    target = ""  # the model's paraphrase of the request may contain the value itself
                self.store.put_forget(key, forget_id, target, ids, "done")
                self.store.conn.execute("UPDATE commands SET status='accepted' WHERE scope=? AND command_id=?",
                                        (key, forget_id))

    def recover(self) -> None:
        """On start-up, finish forgets interrupted mid-cleanup before serving reads."""
        rows = self.store.query("SELECT * FROM forgets WHERE state='pending'")
        with span("memory.recover", pending_forgets=len(rows)) as sp:
            done = 0
            for r in rows:
                try:
                    self._cleanup(r["scope"], r["forget_id"], json.loads(r["event_ids"]))
                    done += 1
                except ServiceError:
                    pass  # deny-list already hides them; cleanup retried on next start or replay
            sp.set_attributes({"completed": done, "still_pending": len(rows) - done})

    # ---------------------------------------------------------------- recall
    def _recall(self, query: dict) -> RecallResult:
        validate_query(query, query_token_limit=self.b2["query_token_limit"])
        key, now, budget = scope_key(query["scope"]), parse_time(query["now"]), query["token_budget"]
        with span("memory.recall", **{"scope.hash": scope_hash(key), "token_budget": budget}) as sp:
            result = self._recall_rounds(query, key, now, budget, sp)
            sp.set_attributes({"items": len(result.items) - 1, "stop_reason": result.stop_reason,
                               "truncated": result.truncated})
            set_result(sp, result.status)
            return result

    def _relevant(self, scored: list[tuple[float, object]]) -> tuple[list, int]:
        """Optional relevance cut (KT4 review: 69% of contexts carried ids outside the reference). Keeps a
        record when its score is at least `min_score` and within `max_gap` of the best one."""
        rel = self.b2.get("relevance") or {}
        if not rel.get("enabled") or not scored:
            return scored, 0
        top = max(sc for sc, _ in scored)
        keep = [(sc, r) for sc, r in scored
                if (rel.get("min_score") is None or sc >= rel["min_score"])
                and (rel.get("max_gap") is None or sc >= top - rel["max_gap"])]
        return keep, len(scored) - len(keep)

    def _recall_rounds(self, query, key, now, budget, sp) -> RecallResult:
        dropped = {"deleted": 0, "future_statement": 0, "expired": 0, "not_indexed": 0, "low_relevance": 0}
        stop_reason, truncated = "index_exhausted", False
        seen: set[str] = set()
        valid: list[tuple[float, object]] = []
        kept: list[int] = []
        lines: list[str] = []
        ranked: list = []
        for round_no, top_k in enumerate(self.b2["search_rounds"], 1):
            with span("index.search", round=round_no, top_k=top_k) as ssp:
                try:
                    with timed_lock(self._index_lock, ssp):
                        hits = self.mem.search(query["text"], filters={"user_id": key}, top_k=top_k,
                                               threshold=0.0).get("results", [])
                except ServiceError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    raise ServiceError("unavailable", f"vector search failed: {type(exc).__name__}",
                                       component="vector_store")
                ssp.set_attribute("hits", len(hits))
            mem_ids = [h["id"] for h in hits if h["id"] not in seen]
            seen.update(mem_ids)
            with span("state.filter") as fsp:
                rows = self.store.rows_by_mem_ids(key, mem_ids)
                for h in hits:
                    if h["id"] not in mem_ids:
                        continue  # seen in an earlier round
                    row = rows.get(h["id"])
                    if row is None:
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
                fsp.set_attributes({f"dropped.{k}": v for k, v in dropped.items()})
            relevant, low = self._relevant(valid)
            dropped["low_relevance"] = low
            ranked = [row for _, row in sorted(relevant, key=lambda x: -x[0])]
            with span("context.pack") as psp:
                replaced = self._superseded(key, now) if self.b2.get("supersession", "off") == "mark" else {}
                lines = [self._render(row, ranked, now, replaced.get(row["event_id"])) for row in ranked]
                kept, truncated = pack_lines(lines, budget, stop_at_first_misfit=False)
                psp.set_attributes({"lines": len(lines), "kept": len(kept), "truncated": truncated})
            if truncated:
                stop_reason = "budget_filled"
                break
            if len(hits) < top_k:
                stop_reason = "index_exhausted"
                break
            if round_no == len(self.b2["search_rounds"]):
                stop_reason, truncated = "search_rounds_exhausted", True
        chosen = sorted((ranked[i] for i in kept), key=lambda r: (r["at"], r["seq"]))
        replaced = self._superseded(key, now) if self.b2.get("supersession", "off") == "mark" else {}
        body = [self._render(r, chosen, now, replaced.get(r["event_id"])) for r in chosen]
        omitted = len(ranked) - len(chosen)
        if truncated and omitted:
            body.append(truncation_marker(omitted))
        warnings = [{"kind": "partial_result", "reason": stop_reason}] if stop_reason == "search_rounds_exhausted" else []
        return RecallResult("ok", context="\n".join(body), truncated=truncated, stop_reason=stop_reason,
                            warnings=warnings,
                            items=[{"event_id": r["event_id"], "kind": r["kind"]} for r in chosen] + [{"dropped": dropped}])

    def _superseded(self, key: str, now) -> dict[str, str]:
        """{event id: mark} for records replaced, as of `now`, by a later record that is already stated and in
        force (C3). A rule effective from a later date replaces the old one only from that date; a historical
        query (`now` in the past) sees no replacement stated after it. Marked, never hidden: history questions
        still need the old value."""
        rows = self.store.query("SELECT event_id, at, effective_from, supersedes FROM events WHERE scope=? AND "
                                "deleted=0 AND attack=0 AND supersedes IS NOT NULL", (key,))
        stated = {r["event_id"]: parse_time(r["at"]) for r in self.store.query(
            "SELECT event_id, at FROM events WHERE scope=? AND deleted=0", (key,))}
        out: dict[str, str] = {}
        for r in sorted(rows, key=lambda r: r["at"]):
            at = parse_time(r["at"])
            since = parse_time(r["effective_from"]) if r["effective_from"] else at
            if at > now or since > now:
                continue
            for old in json.loads(r["supersedes"]):
                # only a later statement replaces an earlier one (deliveries may arrive out of order)
                if old in stated and stated[old] < at:
                    out[old] = f"заменено записью {r['event_id']} с {since:%Y-%m-%d %H:%M} UTC"
        return out

    @staticmethod
    def _render(row, neighbours, now, replaced: str | None = None) -> str:
        marks = [replaced] if replaced else []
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
