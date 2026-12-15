"""Benchmark predictions: one JSONL file per benchmark, ``preds/<bench>.jsonl``. Eval only; reads no GT.

Row formats (keyed by the benchmark's original item id):

- question answering and captioning: ``{"id", "answer"}``;
- grounding (ScanRefer, Multi3DRefer): ``{"id", "point_indices"}`` (row indices of the scan's ``vh_clean_2``
  vertices) plus ``"point_groups"`` (one index list per grounded object) when the episode grounded objects
  separately. Multi3DRefer scores one box per group; without groups the union is one box.

An item that ran but produced no answer is written as ``""`` / ``[]`` (scored as wrong); an item that never ran has
no row.

The per-object groups come from the episode's final answer: ``<run dir>/artifacts/answer.json`` lists its
``grounding`` entries, each with a ``role`` and a ``point_ids`` file (``.npy``, relative to the run dir); the
``target`` entries, in order, are the predicted objects. :func:`point_groups_from_run` reads them and
:func:`export` writes a shippable copy of a prediction folder (original ids, no run metadata) with the groups added.

``python -m pcharness.eval.bench.preds export --preds DIR [--runs DIR] --out DIR``: ``--runs`` holds the run dirs
as ``<runs>/<bench>/<url-quoted id>/``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
from pathlib import Path
from typing import Any, Iterable

BENCHES: tuple[str, ...] = ("scanqa", "scan2cap", "sqa3d", "real3dqa", "msqa", "relspatialqa", "absspatialqa",
                            "pope", "scanrefer", "multi3drefer")
REFER: tuple[str, ...] = ("scanrefer", "multi3drefer")


def _answer_of(row: dict[str, Any]) -> str:
    a = row.get("answer")
    if a is None and isinstance(row.get("prediction"), dict):     # results-row format
        a = row["prediction"].get("answer")
    return a if isinstance(a, str) else ""


def normalise_row(bench: str, row: dict[str, Any]) -> dict[str, Any]:
    """The shippable form of one prediction row (see the module docstring)."""
    if bench in REFER:
        idx = row.get("point_indices")
        if idx is None and isinstance(row.get("prediction"), dict):
            idx = row["prediction"].get("point_indices")
        out: dict[str, Any] = {"id": str(row["id"]), "point_indices": [int(i) for i in (idx or [])]}
        if isinstance(row.get("point_groups"), list):
            out["point_groups"] = [[int(i) for i in g] for g in row["point_groups"]]
        return out
    return {"id": str(row["id"]), "answer": _answer_of(row)}


def read_jsonl(path: str | os.PathLike) -> list[dict[str, Any]]:
    """JSON-object lines of a file (blank and non-object lines are skipped)."""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict) and "id" in r and not isinstance(r["id"], (dict, list)):
                rows.append(r)
    return rows


def read_preds(pred_dir: str | os.PathLike, benches: Iterable[str] = BENCHES) -> dict[str, dict[str, dict]]:
    """``{bench: {id: row}}`` of a prediction folder (rows normalised; a later row for an id wins)."""
    out: dict[str, dict[str, dict]] = {}
    for bench in benches:
        p = Path(pred_dir) / f"{bench}.jsonl"
        if p.is_file():
            out[bench] = {str(r["id"]): normalise_row(bench, r) for r in read_jsonl(p)}
    return out


def write_jsonl(path: str | os.PathLike, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def point_groups_from_run(run_dir: str | os.PathLike) -> list[list[int]] | None:
    """Per-object point index lists of an episode's final answer (``target`` grounding entries, in order), or None
    when the run has no ``artifacts/answer.json``."""
    import numpy as np

    run_dir = Path(run_dir)
    p = run_dir / "artifacts" / "answer.json"
    if not p.is_file():
        return None
    ans = json.loads(p.read_text(encoding="utf-8"))
    groups: list[list[int]] = []
    for g in ans.get("grounding") or []:
        if g.get("role", "target") != "target" or not g.get("point_ids"):
            continue
        groups.append([int(i) for i in np.load(run_dir / g["point_ids"]).reshape(-1).tolist()])
    return groups


def run_dir_of(runs: str | os.PathLike, bench: str, item_id: str) -> Path:
    return Path(runs) / bench / urllib.parse.quote(str(item_id), safe="")


def export(pred_dir: str | os.PathLike, out_dir: str | os.PathLike, runs: str | os.PathLike | None = None,
           benches: Iterable[str] = BENCHES) -> dict[str, Any]:
    """Write ``<out_dir>/<bench>.jsonl`` (sorted by id) from ``pred_dir``; with ``runs``, add ``point_groups`` to
    grounding rows whose run dir has them. A group set whose union differs from ``point_indices`` is not added
    (counted as ``groups_mismatch``). Returns per-bench counts."""
    stats: dict[str, Any] = {}
    preds = read_preds(pred_dir, benches)
    for bench, rows in preds.items():
        st = {"rows": len(rows)}
        if bench in REFER and runs is not None:
            st.update(groups_added=0, groups_mismatch=0, no_run=0, multi_object=0)
            for i, row in rows.items():
                groups = point_groups_from_run(run_dir_of(runs, bench, i))
                if groups is None:
                    st["no_run"] += 1
                    continue
                union = sorted({j for g in groups for j in g})
                if union != sorted(set(row["point_indices"])):
                    st["groups_mismatch"] += 1
                    continue
                row["point_groups"] = groups
                st["groups_added"] += 1
                st["multi_object"] += len(groups) > 1
        write_jsonl(Path(out_dir) / f"{bench}.jsonl", (rows[i] for i in sorted(rows)))
        stats[bench] = st
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pcharness.eval.bench.preds", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="write a shippable copy of a prediction folder")
    e.add_argument("--preds", required=True, help="folder with <bench>.jsonl prediction files")
    e.add_argument("--runs", help="folder with the run dirs (<runs>/<bench>/<url-quoted id>/) for point_groups")
    e.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    st = export(a.preds, a.out, a.runs)
    json.dump(st, sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
