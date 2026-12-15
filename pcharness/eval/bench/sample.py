"""Seeded, stratified benchmark samples that keep scoring units whole, and named subsets. Eval only.

``sample(benches, n, seed)`` returns selection rows ``{"bench", "id", "stratum", "unit"}``. Per benchmark:

- **Units** are scored together and never split: a RelSpatialQA ``group``; a single item everywhere else.
- **Strata:** 3D-POPE by sampling ``type`` (random / popular / adversarial), Multi3DRefer by ``eval_type``; one
  stratum elsewhere.
- **Order:** within a stratum, units are drawn round-robin over scenes (seeded scene order, seeded order within a
  scene), so every scene is used before any scene gets a second unit. Strata are then interleaved one unit at a time
  (seeded stratum order) until the benchmark has at least ``n`` items. ``n`` counts items, so a group may overshoot.
- **Scan2Cap** draws only items whose matched proposal has IoU >= ``scan2cap_min_iou`` (default 0.5) with the
  object's box; a caption of a poorly matched proposal cannot score.

Randomness is ``random.Random(f"{seed}:{bench}:...")`` (string seeds are stable across processes and platforms).

Named subsets (``pcharness/eval/bench/subsets/<name>.json``, :func:`subset_rows`) are fixed id lists, e.g.
``release_v1``, the subset of the published results. ``read_ids_file(path)`` reads any JSONL id list.

CLI: ``python -m pcharness.eval.bench.sample --bench all --n 2 --seed 0 [--out F]``, ``--subset NAME`` or
``--ids-file F``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from pcharness.eval.bench.loaders import gt_rows, parse_benches

SCAN2CAP_MIN_IOU = 0.5
SUBSET_DIR = Path(__file__).resolve().parent / "subsets"


def round_robin(units: list[tuple[str, Any]], rng: random.Random) -> list[tuple[str, Any]]:
    """``[(scene, unit)]`` -> all units ordered so that scenes take turns (seeded scene and within-scene order)."""
    by_scene: dict[str, list[Any]] = defaultdict(list)
    for sc, u in units:
        by_scene[sc].append(u)
    scenes = sorted(by_scene)
    rng.shuffle(scenes)
    for sc in scenes:
        by_scene[sc].sort(key=str)
        rng.shuffle(by_scene[sc])
    out: list[tuple[str, Any]] = []
    depth = 0
    while any(len(by_scene[s]) > depth for s in scenes):
        out += [(sc, by_scene[sc][depth]) for sc in scenes if len(by_scene[sc]) > depth]
        depth += 1
    return out


def units_of(bench: str, rows: list[dict[str, Any]],
             scan2cap_min_iou: float | None = SCAN2CAP_MIN_IOU) -> dict[str, list[tuple[str, str, list[str]]]]:
    """``{stratum: [(scene, unit key, [item ids])]}`` for the ground-truth ``rows`` of ``bench``."""
    strata: dict[str, dict[tuple[str, str], list[str]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        i, sc = str(r["id"]), str(r["scene"])
        if bench == "relspatialqa":
            strata["all"][(sc, str(r["group"]))].append(i)
        elif bench == "pope":
            strata[str(r["type"])][(sc, i)].append(i)
        elif bench == "multi3drefer":
            strata[str(r["eval_type"])][(sc, i)].append(i)
        elif bench == "scan2cap":
            if scan2cap_min_iou is None or float(r["iou"]) >= scan2cap_min_iou:
                strata["all"][(sc, i)].append(i)
        else:
            strata["all"][(sc, i)].append(i)
    return {st: [(sc, u, sorted(ids)) for (sc, u), ids in units.items()] for st, units in strata.items()}


def sample_bench(bench: str, n: int, seed: int = 0, profile: str | None = None,
                 scan2cap_min_iou: float | None = SCAN2CAP_MIN_IOU,
                 rows: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """At least ``n`` items of ``bench`` (fewer only if the benchmark has fewer), whole units, stratified.
    ``rows``: the ground-truth rows (default: the configured download)."""
    if n <= 0:
        return []
    strata = units_of(bench, gt_rows(bench, profile) if rows is None else rows, scan2cap_min_iou)
    order: dict[str, list[tuple[str, Any]]] = {}
    for st in sorted(strata):
        rng = random.Random(f"{seed}:{bench}:{st}")
        order[st] = round_robin([(sc, (u, tuple(ids))) for sc, u, ids in strata[st]], rng)
    names = sorted(order)
    random.Random(f"{seed}:{bench}:strata").shuffle(names)
    out: list[dict[str, Any]] = []
    pos = dict.fromkeys(names, 0)
    while len(out) < n and any(pos[s] < len(order[s]) for s in names):
        for st in names:
            if len(out) >= n:
                break
            if pos[st] < len(order[st]):
                _, (unit, ids) = order[st][pos[st]]
                pos[st] += 1
                out += [{"bench": bench, "id": i, "stratum": st, "unit": unit} for i in ids]
    return out


def sample(benches: str | Iterable[str] | None, n: int, seed: int = 0, profile: str | None = None,
           scan2cap_min_iou: float | None = SCAN2CAP_MIN_IOU) -> list[dict[str, Any]]:
    """:func:`sample_bench` for each benchmark (``None``/``"all"`` = all), concatenated in benchmark order."""
    return [r for b in parse_benches(benches) for r in sample_bench(b, n, seed, profile, scan2cap_min_iou)]


def _check_known(rows: list[dict[str, Any]], profile: str | None, where: str) -> None:
    known: dict[str, set[str]] = {}
    seen: set[tuple[str, str]] = set()
    for r in rows:
        b = r["bench"]
        if b not in known:
            known[b] = {str(g["id"]) for g in gt_rows(b, profile)}
        if r["id"] not in known[b]:
            raise KeyError(f"{where}: {b}/{r['id']} is not an item of the benchmark")
        if (b, r["id"]) in seen:
            raise ValueError(f"{where}: duplicate {b}/{r['id']}")
        seen.add((b, r["id"]))


def read_ids_file(path: str | os.PathLike, benches: str | Iterable[str] | None = None,
                  profile: str | None = None, check: bool = True) -> list[dict[str, Any]]:
    """Selection rows ``{"bench", "id", "stratum", "unit"}`` from a JSONL id file (rows need ``bench`` and ``id``;
    ``stratum`` is kept if present), restricted to ``benches``. With ``check``, KeyError for an id that is not an
    item of its benchmark and ValueError for a duplicate."""
    keep = set(parse_benches(benches))
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                if d["bench"] in keep:
                    rows.append({"bench": d["bench"], "id": str(d["id"]), "stratum": d.get("stratum"),
                                 "unit": d.get("unit", d.get("stratum"))})
    if check:
        _check_known(rows, profile, str(path))
    return rows


def subset_names() -> list[str]:
    """The shipped subset names (``subsets/*.json``)."""
    return sorted(p.stem for p in SUBSET_DIR.glob("*.json"))


def subset_path(name: str) -> Path:
    p = SUBSET_DIR / f"{name}.json"
    if not p.is_file():
        raise KeyError(f"unknown subset {name!r}; shipped: {subset_names()}")
    return p


def subset_rows(name: str, benches: str | Iterable[str] | None = None, profile: str | None = None,
                check: bool = False) -> list[dict[str, Any]]:
    """Selection rows of the shipped subset ``name`` (in benchmark order), restricted to ``benches``."""
    doc = json.loads(subset_path(name).read_text(encoding="utf-8"))
    rows = [{"bench": b, "id": str(i), "stratum": None, "unit": None}
            for b in parse_benches(benches) for i in doc["items"].get(b, [])]
    if check:
        _check_known(rows, profile, f"subset {name}")
    return rows


def write_selection(rows: list[dict[str, Any]], path: str | os.PathLike) -> Path:
    """Write selection rows as JSONL (atomic)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    os.replace(tmp, path)
    return path


def select_tasks(tasks: Iterable[Any], rows: Iterable[dict[str, Any]]) -> list[Any]:
    """The :class:`~pcharness.eval.bench.tasks.BenchTask` objects named by selection ``rows``, in selection order."""
    by_key = {(t.bench, t.item_id): t for t in tasks}
    return [by_key[(r["bench"], str(r["id"]))] for r in rows]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pcharness.eval.bench.sample",
                                 description="Seeded stratified benchmark sample, a shipped subset, or an ids file.")
    ap.add_argument("--bench", default="all")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--n", type=int, help="items per benchmark (whole units; may overshoot)")
    g.add_argument("--subset", help=f"a shipped subset ({', '.join(subset_names())})")
    g.add_argument("--ids-file", help="JSONL rows {bench, id, ...}")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scan2cap-min-iou", type=float, default=SCAN2CAP_MIN_IOU,
                    help="Scan2Cap: only items whose proposal IoU >= this (negative: no filter)")
    ap.add_argument("--profile")
    ap.add_argument("--out", help="write the selection JSONL here")
    a = ap.parse_args(argv)
    if a.ids_file:
        rows = read_ids_file(a.ids_file, a.bench, a.profile)
    elif a.subset:
        rows = subset_rows(a.subset, a.bench, a.profile)
    else:
        rows = sample(a.bench, a.n, a.seed, a.profile, None if a.scan2cap_min_iou < 0 else a.scan2cap_min_iou)
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[r["bench"]] += 1
    for b in parse_benches(a.bench):
        print(f"{b:13s} {counts.get(b, 0):5d}")
    print(f"{'total':13s} {len(rows):5d}")
    if a.out:
        print(f"wrote {write_selection(rows, a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
