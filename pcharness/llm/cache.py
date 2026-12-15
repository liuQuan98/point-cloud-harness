"""Request cache keyed by request hash (for tests and resume; off by default for evaluation runs).

Entries hold only the model reply and metadata (status, text, usage, finish_reason, model). Keys are
request hashes, which never include the API key. Only ``success``, ``truncated`` and ``refusal`` replies are cached.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from .types import LLMResponse

CACHEABLE = ("success", "truncated", "refusal")
DEFAULT_CACHE_DIR = "outputs/cache/llm"
_HASH_RE = re.compile(r"[0-9a-f]{64}")


class RequestCache:
    """Directory of ``<hash[:2]>/<hash>.json`` entries. Relative ``root`` resolves against the repository root."""

    def __init__(self, root: str | Path = DEFAULT_CACHE_DIR) -> None:
        from .client import resolve_repo_path

        self.root = resolve_repo_path(root)

    def _path(self, request_hash: str) -> Path:
        if not _HASH_RE.fullmatch(request_hash):
            raise ValueError("request_hash must be 64 lowercase hex chars")
        return self.root / request_hash[:2] / f"{request_hash}.json"

    def get(self, request_hash: str) -> dict[str, Any] | None:
        """The cached entry, or None (a corrupt entry is treated as a miss)."""
        p = self._path(request_hash)
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def put(self, resp: LLMResponse) -> bool:
        """Store a cacheable response atomically (temp file + rename). Returns True if stored."""
        if resp.status not in CACHEABLE or resp.cached:
            return False
        p = self._path(resp.request_hash)
        p.parent.mkdir(parents=True, exist_ok=True)
        entry = {"status": resp.status, "text": resp.text, "usage": resp.usage, "finish_reason": resp.finish_reason,
                 "model": resp.model, "request_hash": resp.request_hash}
        fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".tmp_", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(entry, f, sort_keys=True)
        os.replace(tmp, p)
        return True

    def __len__(self) -> int:
        return sum(1 for _ in self.root.glob("*/*.json")) if self.root.exists() else 0
