"""Persistent JSONL ledger of LLM attempts, process-safe locks and the global concurrency semaphore.

The ledger is the source of truth for session and day budgets, so they hold across processes. Every
record carries metadata only: timestamp, run, purpose, request hash, status, usage, latency, image counts and image
hashes. **Never the API key and never message content.**

Record kinds (``event`` field):

- ``dispatch``: written under the ledger lock *before* an attempt is sent. This is the charge: one line per attempt,
  retries included (``attempt`` 1, 2, ...). A crash or timeout after it still counts. Session, day and experiment
  counts include every attempt; a run's request count only the first attempt of each request.
- ``result``: outcome of that attempt (status, usage, latency, http_status, finish_reason). Under a patient wait
  policy a result that brought no completion carries
  ``infra_attempt: true`` with the charge's ``charge_day`` and ``budget_scope``: that attempt is refunded (it costs
  nothing and is not charged to the experiment cap), so it leaves the session/day/experiment counts and the run's
  attempts and is counted in ``infra_attempts`` instead. The run's request count is unchanged.
- ``cache_hit``: served from the request cache; ``cached: true``; not charged.
- ``refused``: budget exhausted; nothing was sent; not charged.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from filelock import FileLock, Timeout

from .types import is_cancelled

_REGISTRY_LOCK = threading.Lock()
_PATH_LOCKS: dict[str, threading.RLock] = {}
_MEM_SEMAPHORES: dict[str, threading.BoundedSemaphore] = {}
_RUN_LOCKS: dict[str, threading.Lock] = {}


def local_day(ts: float) -> str:
    """Local calendar day ``YYYY-MM-DD`` of epoch seconds ``ts`` (day budgets reset at local midnight)."""
    return time.strftime("%Y-%m-%d", time.localtime(ts))


@dataclass
class RunCounts:
    """Charged usage of one run, as seen in the ledger: model requests (first attempts), dispatched attempts
    (retries included), new images, first dispatch time. The per-run request budget counts ``requests``
    (transport retries are charged to the session/day/experiment counts and the
    ledger, not to the run's ``max_requests``)."""

    requests: int = 0
    attempts: int = 0
    images: int = 0
    image_hashes: set[str] = field(default_factory=set)
    first_ts: float | None = None
    infra_attempts: int = 0   # refunded attempts without a completion (patient mode)


@dataclass
class LedgerCounts:
    """Aggregates over ``dispatch`` records: per local day (chat-scope calls only; approved-experiment calls are in
    ``day_experiment``), per session id and per run id."""

    day: Counter = field(default_factory=Counter)
    day_experiment: Counter = field(default_factory=Counter)
    session: Counter = field(default_factory=Counter)
    runs: dict[str, RunCounts] = field(default_factory=dict)
    infra_session: Counter = field(default_factory=Counter)   # refunded infra attempts per session

    def apply(self, rec: dict[str, Any]) -> None:
        """Fold one ledger record into the aggregates (``dispatch`` records are charged; a ``result`` with
        ``infra_attempt: true`` refunds its attempt)."""
        if rec.get("event") == "result" and rec.get("infra_attempt"):
            self._refund(rec)
            return
        if rec.get("event") != "dispatch":
            return
        if rec.get("budget_scope") == "experiment":
            self.day_experiment[rec.get("day")] += 1
        else:
            self.day[rec.get("day")] += 1
        self.session[rec.get("session_id")] += 1
        rc = self.runs.setdefault(str(rec.get("run_id")), RunCounts())
        rc.attempts += 1
        if int(rec.get("attempt", 1) or 1) <= 1:
            rc.requests += 1
        rc.images += int(rec.get("images_new", 0))
        rc.image_hashes.update(rec.get("images_new_sha", []))
        ts = rec.get("ts")
        if isinstance(ts, (int, float)) and (rc.first_ts is None or ts < rc.first_ts):
            rc.first_ts = float(ts)

    def _refund(self, rec: dict[str, Any]) -> None:
        day = rec.get("charge_day") or rec.get("day")
        counter = self.day_experiment if rec.get("budget_scope") == "experiment" else self.day
        sid = rec.get("session_id")
        if counter.get(day, 0) > 0:
            counter[day] -= 1
        if self.session.get(sid, 0) > 0:
            self.session[sid] -= 1
        self.infra_session[sid] += 1
        rc = self.runs.setdefault(str(rec.get("run_id")), RunCounts())
        rc.attempts = max(0, rc.attempts - 1)
        rc.infra_attempts += 1


class Ledger:
    """Append-only JSONL ledger at ``path`` (or in memory when ``path`` is None, for mocks and tests).

    Use :meth:`transaction` to read up-to-date counts and append atomically with respect to other threads and
    processes (a ``<path>.lock`` file lock plus an in-process lock). Reading is incremental: each transaction scans
    only bytes appended since the previous one.
    """

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path is not None else None
        self._mem: list[dict[str, Any]] = []
        self._offset = 0
        self.counts = LedgerCounts()
        key = str(self.path.resolve()) if self.path is not None else f"mem:{id(self)}"
        with _REGISTRY_LOCK:
            self._tlock = _PATH_LOCKS.setdefault(key, threading.RLock())
        self._flock = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._flock = FileLock(str(self.path) + ".lock", thread_local=False)
        self._depth = 0

    @contextmanager
    def transaction(self) -> Iterator["Ledger"]:
        """Hold the ledger lock, refresh :attr:`counts` from disk, and yield self (reentrant in one thread)."""
        with self._tlock:
            if self._flock is not None and self._depth == 0:
                self._flock.acquire()
            self._depth += 1
            try:
                self._scan()
                yield self
            finally:
                self._depth -= 1
                if self._flock is not None and self._depth == 0:
                    self._flock.release()

    def append(self, rec: dict[str, Any]) -> None:
        """Append one record (one JSON line, flushed and fsynced) and fold it into :attr:`counts`."""
        with self.transaction():
            if self.path is None:
                self._mem.append(dict(rec))
            else:
                line = (json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
                with open(self.path, "ab") as f:
                    f.write(line)
                    f.flush()
                    os.fsync(f.fileno())
                self._offset += len(line)
            self.counts.apply(rec)

    def records(self) -> list[dict[str, Any]]:
        """All records, oldest first (re-reads the whole file)."""
        if self.path is None:
            return [dict(r) for r in self._mem]
        if not self.path.exists():
            return []
        out = []
        for raw in self.path.read_bytes().splitlines():
            try:
                out.append(json.loads(raw))
            except ValueError:
                continue
        return out

    def _scan(self) -> None:
        if self.path is None or not self.path.exists():
            return
        with open(self.path, "rb") as f:
            f.seek(self._offset)
            chunk = f.read()
        end = chunk.rfind(b"\n")
        if end < 0:
            return
        for raw in chunk[: end + 1].splitlines():
            try:
                self.counts.apply(json.loads(raw))
            except ValueError:
                continue  # a corrupt line is ignored, never fatal
        self._offset += end + 1


class SlotSemaphore:
    """Global concurrency limit: ``n`` slots, each a file lock in ``lock_dir`` (process-safe), or an in-process
    semaphore when ``lock_dir`` is None. Fresh FileLock objects are used per attempt so threads also exclude each
    other."""

    def __init__(self, lock_dir: str | Path | None, n: int, mem_key: str = "default") -> None:
        if n < 1:
            raise ValueError("max_concurrency must be >= 1")
        self.n = n
        self.lock_dir = Path(lock_dir) if lock_dir is not None else None
        if self.lock_dir is not None:
            self.lock_dir.mkdir(parents=True, exist_ok=True)
            self._sem = None
        else:
            with _REGISTRY_LOCK:
                self._sem = _MEM_SEMAPHORES.setdefault(f"{mem_key}:{n}", threading.BoundedSemaphore(n))

    @contextmanager
    def slot(self, cancel: Any, timeout_s: float, poll_s: float = 0.05) -> Iterator[str]:
        """Yield ``"ok"`` holding a slot, ``"cancelled"`` or ``"timeout"`` (holding nothing)."""
        held = None
        end = time.monotonic() + timeout_s
        result = "timeout"
        while True:
            if is_cancelled(cancel):
                result = "cancelled"
                break
            if self._sem is not None:
                if self._sem.acquire(timeout=poll_s):
                    held, result = self._sem, "ok"
                    break
            else:
                for i in range(self.n):
                    lk = FileLock(str(self.lock_dir / f"llm_slot_{i}.lock"), thread_local=False)
                    try:
                        lk.acquire(timeout=0)
                    except Timeout:
                        continue
                    held, result = lk, "ok"
                    break
                if held is not None:
                    break
                time.sleep(poll_s)
            if time.monotonic() >= end:
                break
        try:
            yield result
        finally:
            if held is not None:
                held.release()


@contextmanager
def run_lock(run_id: str, cancel: Any, timeout_s: float, poll_s: float = 0.05) -> Iterator[str]:
    """One request in flight per run (in-process). Yields ``"ok"``, ``"cancelled"`` or ``"timeout"``."""
    with _REGISTRY_LOCK:
        lk = _RUN_LOCKS.setdefault(run_id, threading.Lock())
    end = time.monotonic() + timeout_s
    got, result = False, "timeout"
    while True:
        if is_cancelled(cancel):
            result = "cancelled"
            break
        if lk.acquire(timeout=poll_s):
            got, result = True, "ok"
            break
        if time.monotonic() >= end:
            break
    try:
        yield result
    finally:
        if got:
            lk.release()
