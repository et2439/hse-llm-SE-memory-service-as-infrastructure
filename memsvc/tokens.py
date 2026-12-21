"""Token counting with the serving model's own tokenizer (design_doc §2.1, review of KT3).

The run config names the tokenizer (`"tokenizer"`): a Hugging Face repo or a local directory with
tokenizer.json (Qwen3 for the final runs). `cl100k_base` is kept only so archived KT3/KT4 configs replay unchanged;
it does not match Qwen's counts and must not be used for a hard context limit.
`load_config` calls `configure`; code that never loads a config gets the default below.
"""
from __future__ import annotations

import os
import threading
from functools import lru_cache

DEFAULT_TOKENIZER = os.environ.get("MEMSVC_TOKENIZER", "Qwen/Qwen3-8B-AWQ")
_name = DEFAULT_TOKENIZER
_lock = threading.Lock()


def configure(name: str | None) -> None:
    global _name
    with _lock:
        _name = name or DEFAULT_TOKENIZER


def tokenizer_name() -> str:
    return _name


@lru_cache(maxsize=4)
def _encoder(name: str):
    if name == "cl100k_base":
        import tiktoken
        enc = tiktoken.get_encoding(name)
        return lambda text: len(enc.encode(text, disallowed_special=()))
    from tokenizers import Tokenizer
    path = os.path.join(name, "tokenizer.json")
    if not os.path.exists(path):
        from huggingface_hub import hf_hub_download
        try:  # cached copy first: runs must not depend on the network
            path = hf_hub_download(name, "tokenizer.json", local_files_only=True)
        except Exception:  # noqa: BLE001
            path = hf_hub_download(name, "tokenizer.json")
    tok = Tokenizer.from_file(path)
    # add_special_tokens=False: we count the text that is inserted into a prompt, not a full sequence
    return lambda text: len(tok.encode(text, add_special_tokens=False).ids)


def count_tokens(text: str) -> int:
    return _encoder(_name)(text)
