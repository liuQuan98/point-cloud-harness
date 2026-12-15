"""Experiment directory I/O of the benchmark runner.

::

    outputs/eval/bench/<exp>/experiment.json     runner config (baseline, track, LLM spec, budget, selection)
    outputs/eval/bench/<exp>/results.jsonl       one row per finished episode attempt (append-only; the last row of
                                                 a run key wins)
    outputs/eval/bench/<exp>/<run_key>/          the run directory
    outputs/eval/bench/<exp>/<run_key>.incomplete-<k>/   an unfinished attempt's run dir, renamed on resume (k = 1,
                                                 2, ...; the engine refuses a used run dir)

Row statuses (``results.jsonl`` ``status``): ``done`` (final; the episode ran, whatever its outcome), ``skipped``
(final; no episode was needed), ``task_error`` (final, not retried by default: a deterministic task-construction
error such as a bad item or a missing scene file; ``--retry-failed`` re-runs it), and the non-final infrastructure
statuses re-run on resume by default: ``budget_refused``, ``api_failure`` (the LLM route failed after its retries),
``cancelled`` (an unexpected cancel), ``incomplete``, ``tool_timeout``. An item interrupted by Ctrl-C writes no row.
Old rows with status ``done`` and outcome ``cancelled`` / ``incomplete``, or an ``LLM api_failure`` reason, are re-run
as well (:func:`needs_rerun`).

The experiment directory never holds reference answers.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import subprocess
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from pcharness.runtime.artifacts import atomic_write_bytes

RESULTS = "results.jsonl"
EXPERIMENT = "experiment.json"
#: Row statuses that mark a run key as finished (resume skips it). ``budget_refused`` rows are not final;
#: ``skipped`` marks an intervention that does not apply to the task (no episode was run, no call made);
#: ``task_error`` a deterministic task-construction error (no episode, no call; ``--retry-failed`` re-runs it).
FINAL_STATUSES = ("done", "skipped", "task_error")
#: Non-final statuses of infrastructure failures: re-run on resume by default.
INFRA_STATUSES = ("budget_refused", "api_failure", "cancelled", "incomplete", "tool_timeout")
#: Outcomes of an old ``done`` row that still mean an infrastructure failure (re-run on resume).
INFRA_OUTCOMES_RERUN = ("cancelled", "incomplete")

log = logging.getLogger("pcharness.eval.bench")
REPO_ROOT = Path(__file__).resolve().parents[3]


def read_experiment(exp_dir: str | os.PathLike) -> dict[str, Any]:
    """``experiment.json`` (empty dict if absent)."""
    p = Path(exp_dir) / EXPERIMENT
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def write_experiment(exp_dir: str | os.PathLike, cfg: dict[str, Any]) -> None:
    """Write ``experiment.json`` atomically (sorted keys)."""
    atomic_write_bytes(Path(exp_dir) / EXPERIMENT, (json.dumps(cfg, indent=1, sort_keys=True) + "\n").encode())


#: Lock file of an experiment directory (parallel workers share the directory).
EXP_LOCK = ".exp.lock"


@contextlib.contextmanager
def exp_lock(exp_dir: str | os.PathLike):
    """Exclusive, process-safe lock on an experiment directory (``flock`` on ``<exp_dir>/.exp.lock``). Held around
    every ``results.jsonl`` append and every ``experiment.json`` read-modify-write, so parallel workers of one
    experiment never interleave or lose an update. POSIX: ``fcntl.flock``; Windows (no ``fcntl``):
    ``msvcrt.locking`` on the file's first byte. ``fcntl`` is imported here, never at module level, so the module
    imports on Windows."""
    d = Path(exp_dir)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / EXP_LOCK, "a+") as f:
        try:
            import fcntl
        except ImportError:                 # Windows
            import msvcrt

            f.seek(0)
            while True:
                try:
                    msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)   # retries for about 10 s, then OSError
                    break
                except OSError:
                    continue
            try:
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            return
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def update_experiment(exp_dir: str | os.PathLike, fn: Any) -> dict[str, Any]:
    """Read ``experiment.json``, apply ``fn(cfg)`` (in place) and write it back, all under :func:`exp_lock`.
    Does nothing (returns ``{}``) when the file does not exist."""
    with exp_lock(exp_dir):
        cur = read_experiment(exp_dir)
        if not cur:
            return {}
        fn(cur)
        write_experiment(exp_dir, cur)
        return cur


def read_results(exp_dir: str | os.PathLike) -> list[dict[str, Any]]:
    """Every row of ``results.jsonl`` in file order (a truncated last line, or a line that is not JSON, is ignored
    with a warning; :func:`append_result` repairs a truncated last line before it appends)."""
    p = Path(exp_dir) / RESULTS
    if not p.exists():
        return []
    rows = []
    with open(p, encoding="utf-8", errors="replace") as f:
        for n, line in enumerate(f, 1):
            if not line.endswith("\n"):
                log.warning("%s: line %d is truncated (crash mid-write?); ignored", p, n)
                break
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    log.warning("%s: line %d is not JSON; ignored", p, n)
    return rows


def repair_results(exp_dir: str | os.PathLike) -> Path | None:
    """If ``results.jsonl`` ends in a truncated line (a crash mid-write), move that fragment to
    ``results.jsonl.corrupt-<timestamp>`` and cut the file back to its last complete line, so the next append
    starts on a fresh line. Returns the sidecar path, or None when the file was intact."""
    p = Path(exp_dir) / RESULTS
    if not p.exists() or p.stat().st_size == 0:
        return None
    data = p.read_bytes()
    if data.endswith(b"\n"):
        return None
    cut = data.rfind(b"\n") + 1
    side = p.with_name(f"{RESULTS}.corrupt-{time.strftime('%Y%m%d-%H%M%S')}")
    k = 1
    while side.exists():
        side = p.with_name(f"{RESULTS}.corrupt-{time.strftime('%Y%m%d-%H%M%S')}-{k}")
        k += 1
    side.write_bytes(data[cut:])
    with open(p, "r+b") as f:
        f.truncate(cut)
        f.flush()
        os.fsync(f.fileno())
    log.warning("%s: truncated last line (%d bytes) moved to %s", p, len(data) - cut, side.name)
    return side


def latest_rows(exp_dir: str | os.PathLike) -> dict[str, dict[str, Any]]:
    """``{run_key: last row}``."""
    out: dict[str, dict[str, Any]] = {}
    for r in read_results(exp_dir):
        out[r["run_key"]] = r
    return out


def needs_rerun(row: dict[str, Any] | None, retry_failed: bool = False) -> bool:
    """Whether resume runs the item again: no row, a non-final row (infra statuses), an old ``done`` row whose
    outcome is ``cancelled`` / ``incomplete`` or whose reason is an LLM ``api_failure``, and with ``retry_failed`` also ``failed`` outcomes (runner exceptions) and ``task_error`` rows."""
    if row is None or row.get("status") not in FINAL_STATUSES:
        return True
    if row.get("status") == "done" and (row.get("outcome") in INFRA_OUTCOMES_RERUN
                                        or str(row.get("reason") or "").startswith("LLM api_failure")):
        return True
    if retry_failed and (row.get("outcome") == "failed" or row.get("status") == "task_error"):
        return True
    return False


def append_result(exp_dir: str | os.PathLike, row: dict[str, Any]) -> None:
    """Append one row (one line, flushed and fsynced); a truncated last line is repaired first
    (:func:`repair_results`)."""
    p = Path(exp_dir) / RESULTS
    p.parent.mkdir(parents=True, exist_ok=True)
    with exp_lock(exp_dir):   # parallel workers: no repair of another worker's line mid-write
        repair_results(exp_dir)
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
            f.flush()
            os.fsync(f.fileno())


def _git(args: list[str]) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


@lru_cache(maxsize=1)
def harness_info() -> dict[str, Any]:
    """Run provenance: ``{git_head, dirty, contracts}`` of this checkout; ``git_head``
    and ``dirty`` are None when it is not a git checkout (or git is missing). Computed once per process."""
    from pcharness.contracts import CONTRACTS_VERSION

    head = _git(["rev-parse", "HEAD"])
    status = _git(["status", "--porcelain", "--untracked-files=no"]) if head is not None else None
    return {"git_head": head, "dirty": None if status is None else bool(status), "contracts": CONTRACTS_VERSION}


def data_profile(profile: str | None = None) -> str | None:
    """The resolved data profile (``pcharness.data.roots``), or None when it cannot be resolved."""
    try:
        from pcharness.data import roots

        return roots(profile).profile
    except Exception:  # noqa: BLE001  (provenance only)
        return None


__all__ = ["EXPERIMENT", "EXP_LOCK", "FINAL_STATUSES", "INFRA_STATUSES", "RESULTS", "append_result", "data_profile",
           "exp_lock", "harness_info", "latest_rows", "needs_rerun", "read_experiment", "read_results",
           "repair_results", "update_experiment", "write_experiment"]
