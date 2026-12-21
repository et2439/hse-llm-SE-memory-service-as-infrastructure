"""Run configuration: one frozen JSON file, hashed into every run's metadata."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "final_run.json"
KT3_CONFIG = ROOT / "configs" / "kt3_run.json"  # archived KT3/KT4 runs replay with this one


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    path = Path(path)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["_path"] = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    cfg["_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    from .tokens import configure
    configure(cfg.get("tokenizer"))
    return cfg


def file_sha256(rel_path: str) -> str:
    return hashlib.sha256((ROOT / rel_path).read_bytes()).hexdigest()


def llm_api_key() -> str:
    """Key for the LLM server. Local vLLM needs none; a LAN server started with --api-key needs it."""
    import os
    return os.environ.get("MEMSVC_LLM_API_KEY", "local-vllm")
