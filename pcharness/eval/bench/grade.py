"""Grade benchmark predictions with each benchmark's public metric. Eval only.

``python -m pcharness.eval.bench.grade --gt DIR --preds DIR --out DIR [--subset NAME] [--bench B ...]
[--scenes scannet|DIR] [--judge-base-url URL --judge-model M [--judge-key-env VAR]] [--allow-missing]``

- ``--gt``: GT rows, ``<DIR>/<bench>.jsonl`` (written by the loaders; schema in :mod:`.metrics.benches`), plus an
  optional ``scan2cap_corpus.jsonl`` (``{"key", "captions"}``) for full-split Scan2Cap.
- ``--preds``: predictions, ``<DIR>/<bench>.jsonl`` (:mod:`.preds`). Benchmarks without a prediction file are
  skipped.
- Item selection: without ``--subset`` every GT item is graded (full split); ``--subset predicted`` grades the items
  that have a prediction row; ``--subset NAME`` grades the ids of ``subsets/<NAME>.json`` next to this module (or a
  JSON file path): a list of ``{"bench", "id"}`` objects, ``{bench: [ids]}``, or either under an ``"items"`` /
  ``"ids"`` key. Selected items without a prediction stop the grade unless ``--allow-missing``, which scores them
  as empty answers and reports how many there were.
- ``--scenes``: aligned ScanNet points and instance ids for ScanRefer / Multi3DRefer boxes. ``scannet`` (default)
  reads the ScanNet scans root of the data configuration (``vh_clean_2.ply``, ``.txt`` axis alignment,
  ``.aggregation.json``, ``_vh_clean_2.0.010000.segs.json``); a folder holds ``<scan>.npz`` (``xyz``,
  ``instance``) files instead.
- MSQA: with ``--judge-base-url`` / ``--judge-model`` the GPT-score judge runs (:mod:`.judge`; scores cached in
  ``<out>/judge_cache.jsonl``); ``--judge-scores FILE`` reuses a ``judge_scores.json``; otherwise MSQA's GPT-score
  is reported as pending (its EM metrics are still computed).

Writes ``<out>/scores.json`` and ``<out>/report.md`` (:mod:`.report`) and, when judged, ``<out>/judge_scores.json``
(``{id: score}``).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import shutil
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from pcharness.eval.bench import report as report_mod
from pcharness.eval.bench.judge import DEFAULT_BASE_URL, JudgeConfig, judge_items
from pcharness.eval.bench.metrics.benches import BENCHES, REFER, Context, pred_answer, score_bench
from pcharness.eval.bench.metrics.bootstrap import N_BOOT, SEED
from pcharness.eval.bench.preds import read_jsonl, read_preds

SUBSET_DIR = Path(__file__).resolve().parent / "subsets"


class GradeError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------- scenes
class ScanNetScenes:
    """Aligned ``vh_clean_2`` vertices and per-vertex aggregation ``objectId`` of ScanNet scans (LRU cached)."""

    def __init__(self, profile: str | None = None, keep: int = 24) -> None:
        self.profile, self.keep = profile, keep
        self._cache: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()

    def get(self, scan: str) -> tuple[np.ndarray, np.ndarray]:
        if scan in self._cache:
            self._cache.move_to_end(scan)
            return self._cache[scan]
        from pcharness.data.scannet import ScanNetAdapter
        from pcharness.eval.bench.gt import load_scannet_vertex_gt

        s = ScanNetAdapter().load(scan, aligned=True, voxel_m=None, profile=self.profile, write_sidecar=False)
        v = load_scannet_vertex_gt(scan, self.profile)
        if v.n_vertices != len(s.xyz):
            raise GradeError(f"{scan}: {len(s.xyz)} vertices but {v.n_vertices} segment indices")
        self._cache[scan] = (np.asarray(s.xyz), np.asarray(v.vertex_object))
        while len(self._cache) > self.keep:
            self._cache.popitem(last=False)
        return self._cache[scan]


class DirScenes:
    """``<dir>/<scan>.npz`` files with ``xyz`` (N x 3, aligned) and ``instance`` (N) arrays."""

    def __init__(self, root: str | os.PathLike) -> None:
        self.root = Path(root)

    def get(self, scan: str) -> tuple[np.ndarray, np.ndarray]:
        p = self.root / f"{scan}.npz"
        if not p.is_file():
            raise GradeError(f"scene file not found: {p}")
        with np.load(p) as z:
            return np.asarray(z["xyz"]), np.asarray(z["instance"])


# ---------------------------------------------------------------------------------------------- inputs
def load_gt(gt_dir: str | os.PathLike, benches: Iterable[str]) -> dict[str, list[dict[str, Any]]]:
    out = {}
    for b in benches:
        p = Path(gt_dir) / f"{b}.jsonl"
        if p.is_file():
            out[b] = read_jsonl(p)
    return out


def load_subset(spec: str) -> dict[str, set[str]]:
    """``{bench: {ids}}`` of a subset file (formats in the module docstring)."""
    p = Path(spec)
    if not p.is_file():
        p = SUBSET_DIR / (spec if spec.endswith(".json") else f"{spec}.json")
    if not p.is_file():
        raise GradeError(f"subset {spec!r} not found (looked for a file and for {p})")
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        for k in ("items", "ids"):
            if k in data:
                data = data[k]
                break
    out: dict[str, set[str]] = {}
    if isinstance(data, list):
        for it in data:
            if isinstance(it, dict) and "bench" in it and "id" in it:
                out.setdefault(str(it["bench"]), set()).add(str(it["id"]))
            else:
                raise GradeError(f"subset {p}: list entries must be {{bench, id}} objects")
    elif isinstance(data, dict):
        for b, ids in data.items():
            if b in BENCHES and isinstance(ids, list):
                out[b] = {str(i) for i in ids}
    if not out:
        raise GradeError(f"subset {p}: no benchmark ids found")
    return out


def select(gt: dict[str, list[dict]], preds: dict[str, dict[str, dict]], subset: str | None,
           allow_missing: bool) -> tuple[dict[str, list[dict]], dict[str, list[str]]]:
    """GT rows to grade per benchmark (sorted by scene, id) and the selected ids without a prediction."""
    chosen = None if subset in (None, "predicted") else load_subset(subset)
    rows_out, missing = {}, {}
    for b, rows in gt.items():
        if b not in preds:
            continue
        p = preds[b]
        if subset == "predicted":
            sel = [r for r in rows if str(r["id"]) in p]
        elif chosen is not None:
            if b not in chosen:
                continue
            ids = chosen[b]
            sel = [r for r in rows if str(r["id"]) in ids]
            unknown = ids - {str(r["id"]) for r in sel}
            if unknown:
                raise GradeError(f"{b}: {len(unknown)} subset id(s) not in the GT, e.g. {sorted(unknown)[:3]}")
        else:
            sel = list(rows)
        miss = [str(r["id"]) for r in sel if str(r["id"]) not in p]
        if miss and not allow_missing:
            raise GradeError(f"{b}: {len(miss)} selected item(s) have no prediction, e.g. {miss[:3]} "
                             "(use --subset predicted, or --allow-missing to score them as empty answers)")
        missing[b] = miss
        rows_out[b] = sorted(sel, key=lambda r: (str(r.get("scene", "")), str(r["id"])))
    return rows_out, missing


def _version(pkg: str) -> str | None:
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return None


# ---------------------------------------------------------------------------------------------- grade
def grade(gt_dir, pred_dir, out_dir, *, subset: str | None = None, benches: Iterable[str] | None = None,
          scenes: Any = "scannet", data_profile: str | None = None, judge: JudgeConfig | None = None,
          judge_scores_file: str | None = None, judge_transport=None, allow_missing: bool = False,
          n_boot: int = N_BOOT, seed: int = SEED, title: str | None = None,
          log=lambda s: print(s, file=sys.stderr)) -> dict[str, Any]:
    """Grade and write ``scores.json`` / ``report.md``; returns the scores dict."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    benches = [b for b in (benches or BENCHES) if b in BENCHES]
    gt = load_gt(gt_dir, benches)
    preds = read_preds(pred_dir, benches)
    rows, missing = select(gt, preds, subset, allow_missing)
    if not rows:
        raise GradeError("nothing to grade: no benchmark has both GT rows and a prediction file")
    if any(b in REFER for b in rows):
        if isinstance(scenes, str) and scenes == "scannet":
            scenes = ScanNetScenes(data_profile)
        elif isinstance(scenes, (str, os.PathLike)):
            scenes = DirScenes(scenes)
    corpus = None
    cp = Path(gt_dir) / "scan2cap_corpus.jsonl"
    if subset is None and cp.is_file():
        corpus = {str(r["key"]): list(r["captions"]) for r in read_jsonl(cp) if "key" in r}
    judge_scores, judge_label, judge_stats = None, None, None
    if "msqa" in rows:
        if judge_scores_file:
            raw = json.loads(Path(judge_scores_file).read_text(encoding="utf-8"))
            judge_scores = {str(k): (None if v is None else int(v)) for k, v in raw.get("scores", raw).items()}
            judge_label = raw.get("label") if isinstance(raw.get("label"), str) else f"scores from {judge_scores_file}"
        elif judge is not None:
            items = [{"id": str(r["id"]), "question": str(r.get("judge_question") or r.get("question") or ""),
                      "answer": pred_answer(preds["msqa"].get(str(r["id"]))), "gt": str(r["answers"][0])}
                     for r in rows["msqa"]]
            judge_scores, judge_stats = judge_items(items, judge, cache_path=out / "judge_cache.jsonl",
                                                    transport=judge_transport, log=log)
            judge_label = judge.label()
            (out / "judge_scores.json").write_text(json.dumps({"label": judge_label, "stats": judge_stats,
                                                               "scores": judge_scores}, indent=0) + "\n")
    tmp = out / ".tmp"
    ctx = Context(n_boot=n_boot, seed=seed, tmp_dir=tmp, scenes=scenes, judge_scores=judge_scores,
                  judge_label=judge_label, subset=subset is not None, scan2cap_corpus=corpus)
    result: dict[str, Any] = {}
    for b in BENCHES:
        if b not in rows:
            continue
        t0 = time.time()
        bs = score_bench(b, rows[b], preds[b], ctx)
        result[b] = bs.as_dict()
        pm = next((m for m in bs.metrics if m.primary), None)
        log(f"{b}: {bs.n_items} items, {bs.n_scenes} scenes, "
            f"{pm.name if pm else '-'} = {'-' if not pm or pm.value is None else f'{100 * pm.value:.1f}'} "
            f"({time.time() - t0:.1f}s)")
    shutil.rmtree(tmp, ignore_errors=True)
    sel = ("full split" if subset is None else "items with a prediction" if subset == "predicted"
           else f"subset {subset}")
    n_items = sum(len(r) for r in rows.values())
    scores = {"format": "pch-bench-scores/1", "meta": {
        "title": title, "selection": f"{sel} ({n_items} items)", "subset": subset, "n_boot": n_boot, "seed": seed,
        "judge": judge_label, "judge_stats": judge_stats, "pycocoevalcap": _version("pycocoevalcap"),
        "missing_scored_empty": {b: len(v) for b, v in missing.items() if v},
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, "benches": result}
    report_mod.write(out, scores)
    return scores


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pcharness.eval.bench.grade",
                                 description="Grade benchmark predictions with each benchmark's public metric.")
    ap.add_argument("--gt", required=True, help="folder with <bench>.jsonl GT rows")
    ap.add_argument("--preds", required=True, help="folder with <bench>.jsonl predictions")
    ap.add_argument("--out", required=True, help="output folder (scores.json, report.md)")
    ap.add_argument("--subset", help="'predicted', a subset name under subsets/, or a subset JSON file")
    ap.add_argument("--bench", nargs="+", choices=BENCHES, help="grade only these benchmarks")
    ap.add_argument("--scenes", default="scannet", help="'scannet' (data configuration) or a folder of <scan>.npz")
    ap.add_argument("--data-profile", help="data profile for the ScanNet root")
    ap.add_argument("--allow-missing", action="store_true", help="score selected items without a prediction as empty")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--title", help="system description for the report header")
    j = ap.add_argument_group("MSQA judge (any OpenAI-compatible chat endpoint)")
    j.add_argument("--judge-base-url", help=f"e.g. {DEFAULT_BASE_URL} (a local vLLM server)")
    j.add_argument("--judge-model", help="model name the endpoint serves, e.g. openai/gpt-oss-20b")
    j.add_argument("--judge-key-env", help="name of the environment variable holding the endpoint's API key")
    j.add_argument("--judge-workers", type=int, default=1,
                   help="concurrent requests (1-8; 1 keeps a local server's scores reproducible)")
    j.add_argument("--judge-max-calls", type=int, default=2000, help="hard cap on judge requests")
    j.add_argument("--judge-max-tokens", type=int, default=4096)
    j.add_argument("--judge-temperature", type=float, default=0.0)
    j.add_argument("--judge-allow-remote", action="store_true", help="allow a non-localhost judge endpoint")
    j.add_argument("--judge-scores", help="reuse a judge_scores.json instead of judging")
    a = ap.parse_args(argv)
    judge = None
    if a.judge_base_url or a.judge_model:
        if not (a.judge_base_url and a.judge_model):
            ap.error("--judge-base-url and --judge-model go together")
        judge = JudgeConfig(base_url=a.judge_base_url, model=a.judge_model, key_env=a.judge_key_env,
                            temperature=a.judge_temperature, max_tokens=a.judge_max_tokens, workers=a.judge_workers,
                            max_calls=a.judge_max_calls, allow_remote=a.judge_allow_remote)
    try:
        grade(a.gt, a.preds, a.out, subset=a.subset, benches=a.bench, scenes=a.scenes, data_profile=a.data_profile,
              judge=judge, judge_scores_file=a.judge_scores, allow_missing=a.allow_missing, n_boot=a.n_boot,
              title=a.title)
    except GradeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"wrote {Path(a.out) / 'scores.json'} and {Path(a.out) / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
