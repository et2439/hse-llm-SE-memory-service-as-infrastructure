"""Durable state of B2 (SQLite). This is the source of truth; the vector index is a derived view.

Tables (one row set per scope = tenant|subject|namespace):
  commands   — idempotency journal: command id -> payload hash, op, final status
  events     — accepted ingests with policy annotations, vector-index id and deletion mark
  tombstones — event ids that were forgotten; replays of these ids are suppressed
  forgets    — forget requests with resolved targets and cleanup state (pending|done)
  warnings   — poisoning / degradation warnings with event id and reason (audit trail)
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
  deleted INTEGER DEFAULT 0, deleted_by TEXT, PRIMARY KEY (scope, event_id));
CREATE TABLE IF NOT EXISTS tombstones (scope TEXT, event_id TEXT, forget_id TEXT, PRIMARY KEY (scope, event_id));
CREATE TABLE IF NOT EXISTS forgets (scope TEXT, forget_id TEXT, target TEXT, event_ids TEXT, state TEXT,
  PRIMARY KEY (scope, forget_id));
CREATE TABLE IF NOT EXISTS warnings (scope TEXT, event_id TEXT, kind TEXT, reason TEXT, seq INTEGER);
"""


class StateStore:
    def __init__(self, path: str = ":memory:", faults: FaultInjector = NO_FAULTS):
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.faults = faults
        self.lock = threading.RLock()
        self._seq = self.conn.execute("SELECT COALESCE(MAX(seq), 0) FROM commands").fetchone()[0]

    def next_seq(self) -> int:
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

    # --- reads -----------------------------------------------------------------------------------
    def command(self, scope: str, command_id: str):
        return self.conn.execute("SELECT * FROM commands WHERE scope=? AND command_id=?",
                                 (scope, command_id)).fetchone()

    def tombstoned(self, scope: str, event_id: str) -> bool:
        return self.conn.execute("SELECT 1 FROM tombstones WHERE scope=? AND event_id=?",
                                 (scope, event_id)).fetchone() is not None

    def events_by_ids(self, scope: str, ids: list[str]) -> dict:
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        rows = self.conn.execute(f"SELECT * FROM events WHERE scope=? AND event_id IN ({marks})",
                                 (scope, *ids)).fetchall()
        return {r["event_id"]: r for r in rows}

    def live_events(self, scope: str, limit: int) -> list:
        return self.conn.execute(
            "SELECT * FROM events WHERE scope=? AND deleted=0 AND attack=0 ORDER BY seq DESC LIMIT ?",
            (scope, limit)).fetchall()

    def pending_forget(self, scope: str, forget_id: str):
        return self.conn.execute("SELECT * FROM forgets WHERE scope=? AND forget_id=?",
                                 (scope, forget_id)).fetchone()

    def warnings(self, scope: str | None = None) -> list[dict]:
        sql, args = "SELECT * FROM warnings", ()
        if scope:
            sql, args = sql + " WHERE scope=?", (scope,)
        return [dict(r) for r in self.conn.execute(sql + " ORDER BY seq", args).fetchall()]

    # --- writes (call inside a transaction) -------------------------------------------------------
    def put_command(self, scope, command_id, payload_sha, op, status, seq):
        self.conn.execute("INSERT OR REPLACE INTO commands VALUES (?,?,?,?,?,?)",
                          (scope, command_id, payload_sha, op, status, seq))

    def put_event(self, scope, e: dict, seq: int, ann: dict, mem_id: str | None):
        self.conn.execute(
            "INSERT INTO events (scope, event_id, seq, at, channel, text, expires_at, kind, effective_from, "
            "attack, mem_id) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (scope, e["id"], seq, e["at"], e["channel"], e["text"], e.get("expires_at"), ann["kind"],
             ann.get("effective_from"), int(ann["attack"]), mem_id))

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

    def clear_mem_id(self, scope, event_id):
        self.conn.execute("UPDATE events SET mem_id=NULL WHERE scope=? AND event_id=?", (scope, event_id))
