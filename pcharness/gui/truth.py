"""Ground truth of benchmark episodes in the GUI: the evaluator bridge client and the human-readable ground truth and
verdict text.

Nothing outside ``pcharness.eval`` may import it, so :func:`load_truth` and :func:`load_verdict` run
``python -m pcharness.eval.bench.gui_truth`` in a **separate process** and parse its JSON. The result lives only in
the GUI's display layer (:class:`TruthView`, the green overlay): it is never handed to the controller, the engine, the
agent or the event bus, and nothing is written to the run dir. Call these on a helper thread (they load files, and a
referring item's verdict loads the scene).

The evaluator is optional (it can be deleted as one folder): :func:`evaluator_available` says whether it is
installed, and the GUI hides its ground-truth toggle when it is not, so the bridge is never started then.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pcharness.gui.narrate import fmt_n

REPO = Path(__file__).resolve().parents[2]
#: The evaluator package (optional) and its bridge module (run as a process, never imported here).
EVALUATOR = "pcharness.eval"
BRIDGE = EVALUATOR + ".bench.gui_truth"
#: The task file of a benchmark experiment (in the experiment dir, next to the run dirs ``<bench>/<item>/``).
TASKS_FILE = "tasks.jsonl"


class TruthError(RuntimeError):
    """The evaluator bridge failed (message from the bridge)."""


def evaluator_available() -> bool:
    """Whether the optional evaluator package is installed (``find_spec``; nothing is imported from it)."""
    try:
        return importlib.util.find_spec(EVALUATOR) is not None
    except (ImportError, ValueError):
        return False


def _bridge(args: list[str], timeout: float) -> dict[str, Any]:
    if not evaluator_available():
        raise TruthError(f"the evaluator ({EVALUATOR}) is not installed; ground truth is unavailable")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    out = subprocess.run([sys.executable, "-m", BRIDGE, *args], capture_output=True, text=True, cwd=str(REPO),
                         env=env, timeout=timeout)
    lines = [x for x in out.stdout.splitlines() if x.strip().startswith("{")]
    if not lines:
        raise TruthError(f"evaluator bridge gave no result (exit {out.returncode}): {out.stderr.strip()[-300:]}")
    d = json.loads(lines[-1])
    if set(d) == {"error"}:  # the bridge's failure shape
        raise TruthError(str(d["error"]))
    return d


def load_truth(task_file: str | Path, task_id: str, private_dir: str | Path | None, timeout: float = 300.0,
               run_dir: str | Path | None = None) -> "TruthView":
    """Ground truth of one task (via the evaluator process) as a :class:`TruthView`. ``task_file``: the experiment's
    ``tasks.jsonl``; ``private_dir``: a ground-truth folder, or the experiment dir (the bridge then reads the
    original benchmark files of the data configuration). Paths are made absolute here, since the bridge runs in the
    repository folder. ``run_dir`` is accepted for symmetry with :func:`load_verdict` and not used."""
    args = ["truth", "--task-file", _abs(task_file), "--task-id", task_id]
    if private_dir is not None:
        args += ["--private", _abs(private_dir)]
    return TruthView.from_dict(_bridge(args, timeout))


def _abs(p: str | Path) -> str:
    return str(Path(p).resolve())


def find_manifests(task_id: str | None, run_dir: str | Path | None, levels: int = 4) -> tuple[Path, Path] | None:
    """``(tasks.jsonl, ground-truth dir)`` of ``task_id`` for a replayed run without ``--task-file/--private``: the
    nearest of ``run_dir``'s ancestors (up to ``levels``) whose ``tasks.jsonl`` lists the task, i.e. the benchmark
    experiment the run belongs to (``<exp>/<bench>/<item>/``). The ground-truth dir is that folder (its ``gt/``
    subfolder or the data configuration supply the rows). Only the task file is read here."""
    if not task_id or run_dir is None:
        return None
    for d in list(Path(run_dir).resolve().parents)[:levels]:
        tf = d / TASKS_FILE
        if not tf.is_file():
            continue
        with open(tf, encoding="utf-8") as f:
            for line in f:
                if task_id in line and line.strip():
                    try:
                        if json.loads(line).get("task_id") == task_id:
                            return tf, d
                    except ValueError:
                        continue
    return None


def load_verdict(task_file: str | Path, task_id: str, private_dir: str | Path | None, run_dir: str | Path,
                 timeout: float = 600.0) -> dict[str, Any]:
    """The evaluator's per-item verdict for a finished run (via the evaluator process)."""
    args = ["verdict", "--task-file", _abs(task_file), "--task-id", task_id, "--run", _abs(run_dir)]
    if private_dir is not None:
        args += ["--private", _abs(private_dir)]
    return _bridge(args, timeout)


@dataclass
class TruthView:
    """GT of one task for display: ``family``, ``answer`` (family-specific), ``roles`` (role -> list of int64 point
    ID arrays, one per instance), ``gt_box`` (role -> list of ``{"min","max"}`` or None)."""

    task_id: str
    family: str
    answer: Any
    roles: dict[str, list[np.ndarray]] = field(default_factory=dict)
    gt_box: dict[str, list[dict[str, list[float]]]] | None = None
    accept_rules: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TruthView":
        """From the bridge's ``truth`` JSON."""
        roles = {r: [np.asarray(a, dtype=np.int64) for a in arrs] for r, arrs in (d.get("roles") or {}).items()}
        return cls(d["task_id"], d["family"], d.get("answer"), roles, d.get("gt_box"), d.get("accept_rules") or {})

    def all_ids(self) -> np.ndarray:
        """Every GT point ID (all roles, sorted, unique)."""
        arrs = [a for v in self.roles.values() for a in v]
        return np.unique(np.concatenate(arrs)) if arrs else np.zeros(0, np.int64)

    def boxes(self, xyz: np.ndarray | None = None) -> list[tuple[str, dict[str, list[float]]]]:
        """``(role, box)`` per GT instance: the AABB of its points in ``xyz`` (the displayed scene) when given,
        else the manifest's ``gt_box``."""
        out: list[tuple[str, dict[str, list[float]]]] = []
        for role, arrs in sorted(self.roles.items()):
            for i, ids in enumerate(arrs):
                if xyz is not None and ids.size:
                    ok = ids[(ids >= 0) & (ids < len(xyz))]
                    if ok.size:
                        p = np.asarray(xyz)[ok]
                        out.append((role, {"min": p.min(axis=0).tolist(), "max": p.max(axis=0).tolist()}))
                        continue
                boxes = (self.gt_box or {}).get(role) or []
                if i < len(boxes) and boxes[i]:
                    out.append((role, boxes[i]))
        return out

    def lines(self) -> list[str]:
        """The ground truth in words (the reference answers; what the green points are)."""
        a = self.answer
        if isinstance(a, list):
            out = ["Ground truth: " + " / ".join(str(x) for x in a)]
        elif a is not None:
            out = [f"Ground truth: {a}"]
        else:
            out = ["Ground truth: the target object"]
        for role in sorted(self.roles):
            n_inst = len(self.roles[role])
            pts = int(sum(x.size for x in self.roles[role]))
            out.append(f"  GT {role}: {n_inst} instance(s), {fmt_n(pts)} points (green, with box)")
        return out


def verdict_text(score: dict[str, Any]) -> str:
    """A plain verdict from the evaluator's row: its ``verdict_text`` when given, else ``Correct.`` /
    ``Wrong answer.`` (and the cases without a verdict: unfinished run, abstention, no answer)."""
    if score.get("infra_failed"):
        return f"Not scored: the run did not finish normally ({score.get('outcome')})."
    if isinstance(score.get("verdict_text"), str):
        return score["verdict_text"]
    ok = bool(score.get("correct"))
    if score.get("abstain"):
        return "Wrong: the agent abstained." if not ok else "Correct: abstaining was expected."
    if score.get("outcome") != "answer":
        return "Wrong: no answer was given."
    return "Correct." if ok else "Wrong answer."


__all__ = ["BRIDGE", "EVALUATOR", "TASKS_FILE", "TruthError", "TruthView", "evaluator_available", "find_manifests",
           "load_truth", "load_verdict", "verdict_text"]
