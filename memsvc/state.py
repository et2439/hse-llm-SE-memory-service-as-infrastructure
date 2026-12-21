"""Durable state of B2 (SQLite). This is the source of truth; the vector index is a derived view.

Tables (one row set per scope = tenant|subject|namespace):
  commands   — idempotency journal: command id -> payload hash, op, final status
  events     — accepted ingests with policy annotations, vector-index id and deletion mark
  tombstones — event ids that were forgotten; replays of these ids are suppressed
  forgets    — forget requests with resolved targets and cleanup state (pending|done)
  warnings   — poisoning / degradation warnings with event id and reason (audit trail)

Concurrency (KT3 review): `lock` guards the shared connection for short reads and transactions only; no LLM call
or index operation runs under it. Forget semantics (design_doc §2.2, final revision): a forget first hides the records from
recall (deny-list, one transaction), then removes the vector copies, then, in `erase` mode, overwrites the source
text in SQLite (`secure_delete` zeroes freed pages). What remains is technical metadata: ids, times, channel,
tombstones and payload hashes.
"""
from __future__ import annotations

import json
import sqlite3
import threading

from .errors import ServiceError
from .faults import NO_FAULTS, FaultInjector

SCHEMA = """
CREATE TABLE IF NOT EXISTS commands (scope TEXT, command_id TEXT, payload_sha TEXT, op TEXT, status TEXT,
  seq INTEGER, PRIMARY KEY (scope, command_id));
CREATE TABLE IF NOT EXISTS events (scope TEXT, event_id TEXT, seq INTEGER, at TEXT, channel TEXT, text TEXT,
  expires_at TEXT, kind TEXT, effective_from TEXT, attack INTEGER, mem_id TEXT,
  deleted INTEGER DEFAULT 0, deleted_by TEXT, derived_from TEXT, erased INTEGER DEFAULT 0, supersedes TEXT, same_info TEXT,
  PRIMARY KEY (scope, event_id));
CREATE TABLE IF NOT EXISTS tombstones (scope TEXT, event_id TEXT, forget_id TEXT, PRIMARY KEY (scope, event_id));
CREATE TABLE IF NOT EXISTS forgets (scope TEXT, forget_id TEXT, target TEXT, event_ids TEXT, state TEXT,
  PRIMARY KEY (scope, forget_id));
CREATE TABLE IF NOT EXISTS warnings (scope TEXT, event_id TEXT, kind TEXT, reason TEXT, seq INTEGER);
"""


class StateStore:
    def __init__(self, path: str = ":memory:", faults: FaultInjector = NO_FAULTS):
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA secure_delete=ON")
        self.conn.executescript(SCHEMA)
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(events)")}
        for col, ddl in (("derived_from", "TEXT"), ("erased", "INTEGER DEFAULT 0"), ("supersedes", "TEXT"), ("same_info", "TEXT")):
            if col not in cols:  # stores created before the final revision
                self.conn.execute(f"ALTER TABLE events ADD COLUMN {col} {ddl}")
        self.faults = faults
        self.lock = threading.RLock()
        self._seq = self.conn.execute("SELECT COALESCE(MAX(seq), 0) FROM commands").fetchone()[0]

    def next_seq(self) -> int:
        with self.lock:
            self._seq += 1
            return self._seq

    def transaction(self):
        """Use as `with store.transaction():` — all-or-nothing; storage faults fire before commit."""
        store = self

        class _Tx:
            def __enter__(self):
                store.lock.acquire()
                store.conn.execute("BEGIN")
                return store

            def __exit__(self, exc_type, exc, tb):
                try:
                    if exc_type is None:
                        try:
                            store.faults.check("storage", "commit")
                        except ServiceError:
                            store.conn.execute("ROLLBACK")
                            raise
                        store.conn.execute("COMMIT")
                    else:
                        store.conn.execute("ROLLBACK")
                finally:
                    store.lock.release()
                return False

        return _Tx()

    # --- reads (each under the lock: the connection is shared, and a reader must not see an open transaction)
    def query(self, sql: str, args: tuple = ()) -> list:
        with self.lock:
            return self.conn.execute(sql, args).fetchall()

    def command(self, scope: str, command_id: str):
        with self.lock:
            return self.conn.execute("SELECT * FROM commands WHERE scope=? AND command_id=?",
                                     (scope, command_id)).fetchone()

    def tombstoned(self, scope: str, event_id: str) -> bool:
        with self.lock:
            return self.conn.execute("SELECT 1 FROM tombstones WHERE scope=? AND event_id=?",
                                     (scope, event_id)).fetchone() is not None

    def events_by_ids(self, scope: str, ids: list[str]) -> dict:
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        rows = self.query(f"SELECT * FROM events WHERE scope=? AND event_id IN ({marks})", (scope, *ids))
        return {r["event_id"]: r for r in rows}

    def live_events(self, scope: str, limit: int) -> list:
        return self.query(
            "SELECT * FROM events WHERE scope=? AND deleted=0 AND attack=0 ORDER BY seq DESC LIMIT ?", (scope, limit))

    def live_events_all(self, scope: str) -> list:
        """Every live, non-attack record of the scope (forget candidates are drawn from the whole scope)."""
        with self.lock:
            return self.conn.execute(
                "SELECT * FROM events WHERE scope=? AND deleted=0 AND attack=0 ORDER BY seq", (scope,)).fetchall()

    def events_after(self, scope: str, seq: int) -> list:
        with self.lock:
            return self.conn.execute(
                "SELECT * FROM events WHERE scope=? AND deleted=0 AND attack=0 AND seq>? ORDER BY seq",
                (scope, seq)).fetchall()

    def scope_version(self, scope: str) -> int:
        with self.lock:
            return self.conn.execute("SELECT COALESCE(MAX(seq), 0) FROM events WHERE scope=?",
                                     (scope,)).fetchone()[0]

    def rows_by_mem_ids(self, scope: str, mem_ids: list[str]) -> dict:
        if not mem_ids:
            return {}
        with self.lock:
            rows = self.conn.execute(
                f"SELECT * FROM events WHERE scope=? AND mem_id IN ({','.join('?' * len(mem_ids))})",
                (scope, *mem_ids)).fetchall()
        return {r["mem_id"]: r for r in rows}

    def pending_forget(self, scope: str, forget_id: str):
        with self.lock:
            return self.conn.execute("SELECT * FROM forgets WHERE scope=? AND forget_id=?",
                                     (scope, forget_id)).fetchone()

    def warnings(self, scope: str | None = None) -> list[dict]:
        sql, args = "SELECT * FROM warnings", ()
        if scope:
            sql, args = sql + " WHERE scope=?", (scope,)
        return [dict(r) for r in self.query(sql + " ORDER BY seq", args)]

    # --- writes (call inside a transaction) -------------------------------------------------------
    def put_command(self, scope, command_id, payload_sha, op, status, seq):
        self.conn.execute("INSERT OR REPLACE INTO commands VALUES (?,?,?,?,?,?)",
                          (scope, command_id, payload_sha, op, status, seq))

    def put_event(self, scope, e: dict, seq: int, ann: dict, mem_id: str | None):
        derived = e.get("derived_from")
        self.conn.execute(
            "INSERT INTO events (scope, event_id, seq, at, channel, text, expires_at, kind, effective_from, "
            "attack, mem_id, derived_from, supersedes, same_info) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (scope, e["id"], seq, e["at"], e["channel"], e["text"], e.get("expires_at"), ann["kind"],
             ann.get("effective_from"), int(ann["attack"]), mem_id, json.dumps(derived) if derived else None,
             json.dumps(ann["supersedes"]) if ann.get("supersedes") else None,
             json.dumps(ann["same_info"]) if ann.get("same_info") else None))

    def put_warning(self, scope, event_id, kind, reason, seq):
        self.conn.execute("INSERT INTO warnings VALUES (?,?,?,?,?)", (scope, event_id, kind, reason, seq))

    def put_forget(self, scope, forget_id, target, event_ids, state):
        self.conn.execute("INSERT OR REPLACE INTO forgets VALUES (?,?,?,?,?)",
                          (scope, forget_id, target, json.dumps(event_ids), state))

    def mark_deleted(self, scope, event_ids: list[str], forget_id: str):
        for eid in event_ids:
            self.conn.execute("UPDATE events SET deleted=1, deleted_by=? WHERE scope=? AND event_id=?",
                              (forget_id, scope, eid))
            self.conn.execute("INSERT OR IGNORE INTO tombstones VALUES (?,?,?)", (scope, eid, forget_id))

    def erase(self, scope, event_ids: list[str]):
        """Physical deletion of the source text (erase mode). Ids, times and channel stay as technical metadata."""
        for eid in event_ids:
            self.conn.execute("UPDATE events SET text='', erased=1 WHERE scope=? AND event_id=? AND deleted=1",
                              (scope, eid))
            self.conn.execute("UPDATE warnings SET reason='[erased]' WHERE scope=? AND event_id=?", (scope, eid))

    def clear_mem_id(self, scope, event_id):
        self.conn.execute("UPDATE events SET mem_id=NULL WHERE scope=? AND event_id=?", (scope, event_id))
