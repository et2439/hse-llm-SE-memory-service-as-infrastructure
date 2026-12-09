"""Contract error codes (design_doc §2.3). Every tool failure maps to one of these; never free text."""
from __future__ import annotations

CODES = (
    "invalid_input",      # schema/limits violated; state unchanged
    "forbidden",          # channel or scope not allowed; state unchanged
    "id_conflict",        # same command id, different payload; state unchanged
    "version_conflict",   # stale expected version; state unchanged
    "unavailable",        # a dependency (LLM, embedder, vector store, storage) failed; no confirmation given
    "deadline_exceeded",  # operation deadline hit; no confirmation given
)


class ServiceError(Exception):
    def __init__(self, code: str, message: str, *, component: str | None = None):
        assert code in CODES, code
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.component = component

    def to_dict(self) -> dict:
        return {"error": self.code, "message": self.message, "component": self.component}
