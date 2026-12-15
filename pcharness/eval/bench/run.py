"""Benchmark runner: selected benchmark items x the harness agent, resumable, sequential or in ``--workers``
parallel processes. Eval only.

::

    # plan only (no API key, no network): items, worst-case call estimate per benchmark
    python -m pcharness.eval.bench.run --dry-run --subset release_v1
    python -m pcharness.eval.bench.run --exp try1 --bench scanqa,pope --sample 5 --seed 0 --llm <route> --dry-run
    # offline end to end with the built-in mock answers
    python -m pcharness.eval.bench.run --exp mock1 --bench all --sample 2 --seed 0 --llm mock:builtin
    # live: refused without --confirm-calls N (the approved hard cap; may be below the printed worst case)
    python -m pcharness.eval.bench.run --exp release1 --subset release_v1 --llm <route> --proposal-mask3d labels \\
        --mask3d-source own --confirm-calls 6000 --workers 8

Behaviour:

- **Items:** ``--subset NAME`` (a shipped id list, ``pcharness/eval/bench/subsets/``), ``--sample N --seed S``
  (:func:`pcharness.eval.bench.sample.sample`: N items per benchmark, stratified, whole RelSpatialQA groups) or
  ``--ids-file F``, restricted to ``--bench`` (comma list or ``all``). Items come from the original benchmark files
  (:mod:`pcharness.eval.bench.loaders`); each becomes a :class:`~pcharness.eval.bench.tasks.BenchTask` that passes
  the payload check (:func:`~pcharness.eval.bench.tasks.payload_problems`) before anything runs.
- **Episode** (:func:`~pcharness.eval.bench.episode.episode_options`): the ScanNet scan under its neutral id
  (``scannet_neutral`` adapter), track T1 with edit off, the ``benchmark`` prompt option, the given object
  (captions: the Scan2Cap Mask3D proposal), the observer pose (situated questions: ``view.ego``), and the episode
  budget ``min(task, --max-requests)`` with ``--max-requests`` at most 10. The proposal file is found here,
  evaluator side, from the scan id behind the neutral id; the agent sees only the neutral id and the task text.
- **Mask3D** (``--proposal-mask3d off|masks|labels``; baselines ``full_t1`` / ``full_t1_m3d`` /
  ``full_t1_m3d_labels``). ``--mask3d-source own`` (default): the harness's own Mask3D pipeline's cached masks for
  each scene as loaded (scores, ScanNet200 labels, standard post-filter), filled beforehand with
  ``pcharness/eval/scripts/mask3d_precompute.py --scenes scannet_neutral:<id>`` (the cache key is the xyz
  fingerprint, so masks computed for ``scannet:<scan>`` are found too). ``--mask3d-source proposals``: the Scan2Cap
  Mask3D proposal files (unscored), the own cache where a scene has none. The runner refuses to plan if a scene has
  no masks from the chosen source.
- **Action batches:** ``--max-batch N`` actions per model reply (default 4); locked per experiment.
- **Shared machinery** (:mod:`pcharness.eval.bench.episode_loop`): worst-case call estimate, ``--confirm-calls`` gate (no client is
  built without it), ``--budget-profile`` (live only), one client per batch, ledgered calls, resume (finished run
  keys are skipped, an unfinished run dir is renamed ``*.incomplete-<k>``), ``--retry-failed``, locked experiment
  fields, run provenance, Ctrl-C leaves the interrupted item without a row (exit 130), infrastructure failures re-run
  on resume, 3 consecutive ``api_failure`` items stop the batch (exit 3), ``--confirm-calls N`` is a hard cap that
  may be below the worst case (the batch stops cleanly, exit 3, before the first item that no longer fits), and the
  tool watchdog (``--tool-timeout-s``) stops the batch on a stuck action (exit 3).
- **Patient mode** (default): outages, 429/5xx, empty bodies and out-of-credit states are waited out and the same
  request is retried in place; the batch stops (exit 3, resumable) after ``--max-wait-h`` hours of waiting.
  ``--no-patient`` restores bounded retries.
- **Soft request cap and images:** ``--max-requests`` (10) is the model-visible budget; ``--hard-max-requests``
  (default 15) the hidden ceiling. No image cap and no context eviction by default.
- **Task errors:** deterministic task-construction errors (payload check, unknown item, missing scene or proposal
  file) are recorded as final ``task_error`` rows and skipped (``--retry-failed`` re-runs them).
- **Output** (``outputs/eval/bench/<exp>/``): ``experiment.json``, ``tasks.jsonl`` (full task records, eval side),
  ``results.jsonl`` (one row per attempt), run dirs ``<bench>/<id>/`` (the item id with characters outside
  ``[A-Za-z0-9._~-]`` percent-encoded), and the predictions ``preds/<bench>.jsonl``: ``{"id", "answer"}``, or for
  ScanRefer / Multi3DRefer ``{"id", "point_indices", "point_groups"}`` (the union of the target groundings' point
  ids, and one sorted id list per grounded object), plus ``pred_items.jsonl`` (status, run id, wall time, cost per
  item). Runs that ended without an answer are written as ``""`` (refer: empty lists); items never run are absent.
- **Offline backends:** ``mock:FILE``; ``mock:DIR`` (first of ``<task_id>.txt``, ``<bench>.txt``,
  ``<template_id>.txt``, ``<answer_kind>.txt``, ``default.txt``); ``mock:builtin`` (:data:`MOCK_SCRIPTS`, written to
  ``<exp>/mock_scripts/``); ``replay:EXP_DIR`` (``EXP_DIR/<run_key>/``).
- **Parallel workers** (``--workers W``, 1..8): the parent plans, passes every gate and writes ``experiment.json`` /
  ``tasks.jsonl``, deals the pending items round-robin into W key lists and starts W worker processes of this CLI,
  each with ``--confirm-calls N // W`` as its own hard cap. Ctrl-C / SIGTERM is forwarded once to every worker.

Exit codes: 0 done (or dry run), 1 usage error, 2 call gate refused, 3 stopped resumably, 130 interrupted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import quote

from pcharness.eval.bench.baselines import Baseline, baseline_registry, get_baseline
from pcharness.eval.bench.episode import HARD_REQUEST_CAP, MASK3D_SOURCES, MAX_IMAGES, REQUEST_CAP, episode_options
from pcharness.eval.bench.loaders import BENCHES, REFER, parse_benches
from pcharness.eval.bench.tasks import BenchTask, read_tasks, write_tasks
from pcharness.eval.bench.episode_loop import (DEFAULT_MAX_WAIT_H, DEFAULT_TOOL_TIMEOUT_S, EXIT_INTERRUPTED,
                                               RESERVED_EXP, UNCHECKED, BatchFrontend, Episode, add_robustness_args,
                                               budget_gate, call_estimate, confirm_gate, episode_loop, is_live,
                                               load_ref, locked_diff_text, locked_mismatch, pending, retry_note)
from pcharness.eval.bench.expio import (FINAL_STATUSES, append_result, data_profile, exp_lock, harness_info,
                                        latest_rows, read_experiment, read_results, write_experiment)
from pcharness.runtime.batch import FRONT_END_MAX_BATCH, MAX_BATCH_LIMIT
from pcharness.runtime.first_view import FRONT_END_FIRST_VIEW

REPO = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = REPO / "outputs" / "eval" / "bench"
FORMAT = "pch-bench-experiment/1"
FRONT_END = "pcharness.eval.bench.run"
#: Names under the output root that are not experiments.
RESERVED = (*RESERVED_EXP, "judge_cache")
#: Experiment fields that must match on resume.
LOCKED = ("llm", "baseline", "track", "max_requests", "max_images", "first_view", "proposal_mask3d", "selection_key",
          "max_batch", "reasoning_effort", "max_completion_tokens", "keep_images", "data_profile",
          "hard_max_requests", "mask3d_source")
LOCKED_DEFAULTS: dict[str, Any] = {"data_profile": UNCHECKED}
#: ``--proposal-mask3d`` -> the baseline whose tool set the episode uses.
BASELINE_FOR = {"off": "full_t1", "masks": "full_t1_m3d", "labels": "full_t1_m3d_labels"}
MOCK_BUILTIN = "mock:builtin"
#: Most worker processes of one invocation (``--workers``): the LLM concurrency limit.
MAX_WORKERS = 8
PRED_DIR = "preds"
ITEMS_FILE = "pred_items.jsonl"

#: The built-in mock answers (``--llm mock:builtin``), one script per answer format; situated questions call
#: ``view.ego`` first, captions show the given object, referring items ground the first coarse candidate.
MOCK_SCRIPTS: dict[str, list[str]] = {
    "default.txt": ['answer.final {"answer":"Answer: white.","grounding":[],"confidence":0.2,'
                    '"limitations":"mock answer"}'],
    "situated_qa.txt": ['view.ego {}',
                        'answer.final {"answer":"left","grounding":[],"confidence":0.2,"limitations":"mock answer"}'],
    "yesno.txt": ['answer.final {"answer":"Yes","grounding":[],"confidence":0.2,"limitations":"mock answer"}'],
    "mc.txt": ['answer.final {"answer":"B","grounding":[],"confidence":0.2,"limitations":"mock answer"}'],
    "caption.txt": ['select.show {"handles":["obj:1"]}',
                    'answer.final {"answer":"this is a brown wooden chair. it is next to the table.",'
                    '"grounding":[{"handle":"obj:1","role":"target"}],"confidence":0.2,"limitations":"mock answer"}'],
    "refer.txt": ['candidate.propose {"scale":"coarse"}',
                  'answer.final {"answer":"the described object","grounding":[{"handle":"ps:1/c:1","role":"target"}],'
                  '"confidence":0.2,"limitations":"mock answer"}'],
}


def safe_name(item_id: str) -> str:
    """The run dir name of an item id: characters outside ``[A-Za-z0-9._~-]`` percent-encoded (reversible)."""
    s = quote(str(item_id), safe="")
    return s.replace(".", "%2E") if s in (".", "..") else s


@dataclass(frozen=True)
class BenchItem:
    """One benchmark episode to run."""

    task: BenchTask

    @property
    def key(self) -> str:
        """The run key and run dir: ``<bench>/<safe item id>``."""
        return f"{self.task.bench}/{safe_name(self.task.item_id)}"


@dataclass
class BenchRunConfig:
    """Everything a batch needs (see :func:`main` for the CLI)."""

    exp: str
    llm: str
    selection: dict[str, Any]
    benches: tuple[str, ...]
    out_root: Path = DEFAULT_ROOT
    max_requests: int = REQUEST_CAP
    max_images: int | None = MAX_IMAGES
    hard_max_requests: int = HARD_REQUEST_CAP
    first_view: str = FRONT_END_FIRST_VIEW
    max_batch: int = FRONT_END_MAX_BATCH
    proposal_mask3d: str = "off"
    mask3d_cache: Path | None = None
    mask3d_source: str = "own"
    budget_profile: str | None = None
    retry_failed: bool = False
    keep_images: int | None = None
    reasoning_effort: str = "medium"
    max_completion_tokens: int = 16000
    profile: str | None = None
    tool_timeout_s: float = DEFAULT_TOOL_TIMEOUT_S
    patient: bool = True
    max_wait_h: float = DEFAULT_MAX_WAIT_H
    workers: int = 1
    worker_keys: Path | None = None
    worker_tag: str | None = None

    @property
    def selection_key(self) -> str:
        s = self.selection
        if s.get("mode") in ("ids_file", "subset"):
            return f"{s['mode']}:{s.get('name', '')}:{s['ids_sha256'][:16]}"
        return f"sample:n={s['n']},seed={s['seed']},scan2cap_min_iou={s.get('scan2cap_min_iou')}"


# ------------------------------------------------------------------------------------------------ items
def _rows_sha(rows: list[dict[str, Any]]) -> str:
    return hashlib.sha256("".join(f"{r['bench']}\t{r['id']}\n" for r in rows).encode()).hexdigest()


def selection_rows(benches: str | None, *, sample_n: int | None = None, seed: int = 0, ids_file: str | None = None,
                   subset: str | None = None, profile: str | None = None, scan2cap_min_iou: float | None = None
                   ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """``(selection rows, selection record)`` from a shipped subset, an ids file or a seeded sample."""
    from pcharness.eval.bench import sample as S

    if subset:
        rows = S.subset_rows(subset, benches, profile)
        rec = {"mode": "subset", "name": subset, "ids_sha256": _rows_sha(rows)}
    elif ids_file:
        rows = S.read_ids_file(ids_file, benches, profile, check=False)
        rec = {"mode": "ids_file", "ids_file": str(Path(ids_file).resolve()), "ids_sha256": _rows_sha(rows)}
    else:
        iou = S.SCAN2CAP_MIN_IOU if scan2cap_min_iou is None else (None if scan2cap_min_iou < 0 else scan2cap_min_iou)
        rows = S.sample(benches, int(sample_n or 0), seed, profile, iou)
        rec = {"mode": "sample", "n": int(sample_n or 0), "seed": int(seed), "scan2cap_min_iou": iou}
    return rows, rec


def tasks_for(rows: list[dict[str, Any]], profile: str | None = None, check: bool = True,
              errors: list[dict[str, Any]] | None = None) -> list[BenchTask]:
    """The :class:`BenchTask` of every selection row, in selection order. ``check`` runs the payload check and raises
    ValueError on any problem; rows that are not items of their benchmark raise KeyError. With an ``errors`` list,
    those deterministic task errors are appended there instead (``{bench, id, key, task_id?, reason}``; the runner
    records them as ``task_error`` rows) and the bad rows are left out."""
    from pcharness.eval.bench.loaders import gt_rows
    from pcharness.eval.bench.tasks import payload_problems, task_from_row

    want: dict[str, set[str]] = {}
    for r in rows:
        want.setdefault(r["bench"], set()).add(str(r["id"]))
    by: dict[tuple[str, str], BenchTask] = {}
    bad: list[str] = []
    for bench, ids in want.items():
        for g in gt_rows(bench, profile):
            i = str(g["id"])
            if i not in ids:
                continue
            try:
                t = task_from_row(g)
            except (KeyError, ValueError) as e:
                if errors is None:
                    raise
                errors.append({"bench": bench, "id": i, "key": f"{bench}/{safe_name(i)}",
                               "reason": f"task: {type(e).__name__}: {e}"[:500]})
                continue
            if check:
                probs = payload_problems(t, g)
                if probs:
                    bad.append(f"{bench}/{i}: {probs}")
                    if errors is not None:
                        errors.append({"bench": bench, "id": i, "key": f"{bench}/{safe_name(i)}",
                                       "task_id": t.task_id, "reason": f"payload check: {probs}"[:500]})
                        continue
            by[(bench, i)] = t
    if bad and errors is None:
        raise ValueError(f"payload check failed for {len(bad)} task(s): {bad[:5]}")
    failed = {(e["bench"], str(e["id"])) for e in errors or []}
    missing = [r for r in rows if (r["bench"], str(r["id"])) not in by and (r["bench"], str(r["id"])) not in failed]
    if missing and errors is None:
        raise KeyError(f"not items of their benchmark: {[str(r['bench']) + '/' + str(r['id']) for r in missing][:5]}")
    for r in missing:
        errors.append({"bench": r["bench"], "id": str(r["id"]), "key": f"{r['bench']}/{safe_name(str(r['id']))}",
                       "reason": "task: not an item of the benchmark"})
    return [by[(r["bench"], str(r["id"]))] for r in rows if (r["bench"], str(r["id"])) in by]


# ------------------------------------------------------------------------------------------------ front end
def _offline_script(spec: str, task: BenchTask) -> str:
    """The ``mock:FILE`` spec for a ``mock:DIR`` (module docstring), or ``spec`` unchanged."""
    kind, _, arg = spec.partition(":")
    p = Path(arg)
    if kind == "mock" and p.is_dir():
        for name in (f"{task.task_id}.txt", f"{task.bench}.txt", f"{task.template_id}.txt",
                     f"{task.answer_kind}.txt", "default.txt"):
            if (p / name).exists():
                return f"mock:{p / name}"
        raise FileNotFoundError(f"no mock script for {task.task_id} ({task.bench}, {task.answer_kind}) in {p}")
    return spec


def write_mock_scripts(d: Path) -> Path:
    """Write :data:`MOCK_SCRIPTS` into ``d`` and return it."""
    d.mkdir(parents=True, exist_ok=True)
    for name, lines in MOCK_SCRIPTS.items():
        (d / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return d


def proposals_path_of(task: BenchTask, profile: str | None = None) -> Path | None:
    """The Scan2Cap Mask3D proposal file of the task's scan (evaluator side), or None when not configured."""
    from pcharness.eval.bench.loaders import proposals_path
    from pcharness.eval.bench.scenes import scan_of

    try:
        return proposals_path(scan_of(task.scene_ref), profile=profile)
    except KeyError:
        return None


class BenchFrontend(BatchFrontend):
    """Benchmark items for :func:`pcharness.eval.bench.episode_loop.episode_loop`. Deterministic build errors (a missing scene or
    proposal file, a bad item) are ``task_error`` rows: recorded, skipped, not retried by default."""

    task_errors = (FileNotFoundError, KeyError, ValueError)

    def __init__(self, cfg: BenchRunConfig, baseline: Baseline, exp_dir: Path, llm_spec: str | None = None) -> None:
        self.cfg, self.baseline, self.exp_dir = cfg, baseline, exp_dir
        self.llm_spec = llm_spec or cfg.llm
        self.live = is_live(cfg.llm)
        self.scene_cache: dict[str, Any] = {}

    def budget(self, item: BenchItem) -> tuple[int, int | None]:
        want = int(item.task.max_requests or REQUEST_CAP)
        mi = self.cfg.max_images
        return max(1, min(want, int(self.cfg.max_requests), REQUEST_CAP)), None if mi is None else int(mi)

    def hard_max_requests(self, item: BenchItem) -> int:
        """The hidden ceiling: ``--hard-max-requests`` (default 15), never below the item's ``max_requests``."""
        return max(self.budget(item)[0], int(self.cfg.hard_max_requests))

    def run_id(self, exp: str, item: BenchItem) -> str:
        return f"{exp}.{item.task.task_id}.{uuid.uuid4().hex[:6]}"   # neutral: no item id in the ledger

    def row_fields(self, item: BenchItem) -> dict[str, Any]:
        t = item.task
        return {"task_id": t.task_id, "bench": t.bench, "item_id": t.item_id, "answer_kind": t.answer_kind,
                "template_id": t.template_id, "baseline": self.baseline.name, "track": self.baseline.track}

    def config(self, item: BenchItem, run_id: str, max_requests: int, max_images: int) -> dict[str, Any]:
        c, t = self.cfg, item.task
        return {"mode": "eval", "front_end": FRONT_END, "exp": c.exp, "task_id": t.task_id, "run_key": item.key,
                "baseline": self.baseline.to_dict(), "llm": c.llm, "live": self.live, "max_requests": max_requests,
                "max_images": max_images, "keep_images": c.keep_images, "reasoning_effort": c.reasoning_effort,
                "max_completion_tokens": c.max_completion_tokens, "driver": "pcharness.agent",
                "task": t.prompt, **({"question": t.question} if t.question else {}),
                "bench": {"bench": t.bench, "item_id": t.item_id, "answer_kind": t.answer_kind,
                          "template_id": t.template_id, "note": "evaluator side; never shown to the agent"}}

    def build(self, item: BenchItem, run_dir: Path, run_id: str, config: dict[str, Any]) -> Episode:
        from pcharness.agent.loop import DEFAULT_INITIAL_VIEWS
        from pcharness.render import Renderer
        from pcharness.runtime import Engine
        from pcharness.runtime.approval import AutoDeny
        from pcharness.scene import SceneStore
        from pcharness.scene.transform import IDENTITY

        t = item.task
        mr, mi = self.budget(item)
        scene = load_ref(dict(t.scene_ref, load_opts={**t.scene_ref.get("load_opts", {}),
                                                        **({"profile": self.cfg.profile} if self.cfg.profile else {})}),
                          self.scene_cache)
        kw = {"cache_root": self.cfg.mask3d_cache} if self.cfg.mask3d_cache else {}
        o = episode_options(t, scene, proposals_path=proposals_path_of(t, self.cfg.profile),
                            proposal_mask3d=self.cfg.proposal_mask3d, max_images=mi, mask3d_cache_kw=kw,
                            mask3d_source=self.cfg.mask3d_source)
        reg = baseline_registry(self.baseline, False, mask3d=o.mask3d)
        config = dict(config, benchmark=o.config, proposal_mask3d=self.cfg.proposal_mask3d)
        if o.config.get("mask3d"):
            config["mask3d"] = o.config["mask3d"]
        scene_info = {"initial_transform": [list(r) for r in IDENTITY]}   # the dataset scene as loaded
        eng = Engine(SceneStore(scene, seed=0), Renderer(), reg, run_dir, track=self.baseline.track, edit=False,
                     approval_policy=AutoDeny(), run_id=run_id, stale_observation="error", config=config,
                     scene_info=scene_info, first_view=self.cfg.first_view, max_batch=self.cfg.max_batch,
                     **o.engine_kw)
        return Episode(eng, t.prompt, min(mr, o.max_requests), mi, DEFAULT_INITIAL_VIEWS, o.prompt_options,
                       hard_max_requests=self.hard_max_requests(item))

    def offline_llm(self, item: BenchItem, max_requests: int, max_images: int) -> Any:
        from pcharness.agent.backends import make_llm

        spec = self.llm_spec
        kind, _, arg = spec.partition(":")
        if kind == "replay" and (Path(arg) / item.key / "events.jsonl").exists():
            spec = f"replay:{Path(arg) / item.key}"
        return make_llm(_offline_script(spec, item.task), max_requests=max_requests, max_images=max_images)

    def finish(self, item: BenchItem, row: dict[str, Any], run_dir: Path) -> None:
        """A short prediction summary in the row (the prediction files are re-extracted from the run dir)."""
        from pcharness.eval.bench.answer import extract_prediction

        if not row.get("run_dir"):
            return
        try:
            pred = extract_prediction(run_dir, item.task.item_id, item.task.answer_kind)
        except Exception as e:  # noqa: BLE001  (a broken answer artifact is recorded, not fatal)
            row["prediction_error"] = f"{type(e).__name__}: {e}"[:300]
            return
        if pred is None:
            row["prediction"] = None
        elif "point_indices" in pred:
            row["prediction"] = {"n_points": len(pred["point_indices"]), "n_groups": len(pred["point_groups"])}
        else:
            row["prediction"] = {"answer": pred["answer"][:300]}


# ------------------------------------------------------------------------------------------------ predictions
@dataclass
class PredRecord:
    """One item's outcome: the extracted answer (or refer point ids and groups), the episode status
    (``"success"`` or a failure kind), and bookkeeping (run id, wall time, cost)."""

    bench: str
    id: str
    answer: str | None = None
    point_indices: list[int] | None = None
    point_groups: list[list[int]] | None = None
    status: str = "success"
    run_id: str | None = None
    wall_s: float | None = None
    cost: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def pred_row(self) -> dict[str, Any]:
        """The row of ``preds/<bench>.jsonl``: a failed or unanswered item is ``""`` (refer: empty lists)."""
        ok = self.status == "success"
        if self.bench in REFER:
            idx = self.point_indices if ok and self.point_indices is not None else []
            groups = self.point_groups if ok and self.point_groups is not None else []
            return {"id": self.id, "point_indices": [int(i) for i in idx],
                    "point_groups": [[int(i) for i in g] for g in groups]}
        return {"id": self.id, "answer": self.answer if ok and isinstance(self.answer, str) else ""}


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def write_preds(exp_dir: str | os.PathLike, records: Iterable[PredRecord]) -> dict[str, int]:
    """Write ``<exp_dir>/preds/<bench>.jsonl`` (last record per item, sorted by id) and ``pred_items.jsonl``.
    Benchmark files without records now are removed. Returns ``{bench: n_rows}``."""
    exp_dir = Path(exp_dir)
    pdir = exp_dir / PRED_DIR
    pdir.mkdir(parents=True, exist_ok=True)
    last: dict[tuple[str, str], PredRecord] = {}
    for r in records:
        if r.bench not in BENCHES:
            raise ValueError(f"unknown benchmark {r.bench!r}")
        last[(r.bench, str(r.id))] = r
    by: dict[str, list[PredRecord]] = {}
    for (bench, _), rec in last.items():
        by.setdefault(bench, []).append(rec)
    items = []
    for bench in BENCHES:
        p = pdir / f"{bench}.jsonl"
        recs = sorted(by.get(bench, []), key=lambda r: str(r.id))
        if recs:
            _write_jsonl(p, (r.pred_row() for r in recs))
        elif p.exists():
            p.unlink()
        items += [{"bench": bench, "id": r.id, "status": r.status, "run_id": r.run_id, "wall_s": r.wall_s,
                   "cost": r.cost} for r in recs]
    _write_jsonl(exp_dir / ITEMS_FILE, items)
    return {b: len(v) for b, v in by.items()}


def read_preds(pred_dir: str | os.PathLike) -> dict[str, dict[str, dict[str, Any]]]:
    """``{bench: {id: row}}`` of a ``preds/`` folder (lines that are not JSON objects with an id are skipped)."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for bench in BENCHES:
        p = Path(pred_dir) / f"{bench}.jsonl"
        if not p.is_file():
            continue
        rows: dict[str, dict[str, Any]] = {}
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                r = json.loads(line) if line.strip() else None
            except ValueError:
                continue
            if isinstance(r, dict) and "id" in r and not isinstance(r["id"], (dict, list)):
                rows[str(r["id"])] = r
        out[bench] = rows
    return out


def prediction_records(exp_dir: str | Path) -> list[PredRecord]:
    """One :class:`PredRecord` per finished item of the experiment (last row per run key), extracted from the run
    dir's ``answer.json``. Rows stopped by a budget refusal or an infrastructure failure are not finished: those
    items stay absent."""
    from pcharness.eval.bench.answer import extract_prediction

    exp_dir = Path(exp_dir)
    live = bool(read_experiment(exp_dir).get("live"))
    attempts: dict[str, list[dict[str, Any]]] = {}
    for r in read_results(exp_dir):
        attempts.setdefault(r["run_key"], []).append(r)
    out = []
    for _, r in sorted(latest_rows(exp_dir).items()):
        if r.get("status") not in FINAL_STATUSES or r.get("status") in ("skipped", "task_error") or "bench" not in r:
            continue
        if r.get("outcome") in ("cancelled", "incomplete") or str(r.get("reason") or "").startswith("LLM api_failure"):
            continue
        pred = None
        if r.get("run_dir"):
            try:
                pred = extract_prediction(exp_dir / r["run_dir"], r["item_id"], r["answer_kind"])
            except Exception:  # noqa: BLE001  (recorded in the row by the runner; scored as no answer)
                pred = None
        cost = None  # live: costs come from the ledger by run id
        if not live:
            cost = {"requests": 0, "images": 0}
            for a in attempts.get(r["run_key"], [r]):
                cost["requests"] += int(a.get("requests") or 0)
                cost["images"] += int(a.get("images") or 0)
                for k, v in (a.get("usage") or {}).items():
                    if isinstance(v, int):
                        cost[k] = cost.get(k, 0) + v
        out.append(PredRecord(bench=r["bench"], id=str(r["item_id"]),
                              answer=None if pred is None else pred.get("answer"),
                              point_indices=None if pred is None else pred.get("point_indices"),
                              point_groups=None if pred is None else pred.get("point_groups"),
                              status="success" if pred is not None else str(r.get("outcome") or "failed"),
                              run_id=r.get("run_id"), wall_s=r.get("wall_s"), cost=cost))
    return out


def write_predictions(exp_dir: str | Path) -> dict[str, int]:
    """Rewrite ``<exp_dir>/preds/`` and ``pred_items.jsonl`` from the experiment's runs. Returns ``{bench: n}``."""
    return write_preds(exp_dir, prediction_records(exp_dir))


def is_bench_experiment(exp_dir: str | Path) -> bool:
    """Whether ``exp_dir`` was written by this runner."""
    return read_experiment(exp_dir).get("format") == FORMAT


# ------------------------------------------------------------------------------------------------ batch
def _exp_config(cfg: BenchRunConfig, baseline: Baseline) -> dict[str, Any]:
    return {"format": FORMAT, "front_end": FRONT_END, "exp": cfg.exp, "benches": list(cfg.benches),
            "selection": cfg.selection, "selection_key": cfg.selection_key, "llm": cfg.llm, "live": is_live(cfg.llm),
            "baseline": baseline.name, "track": baseline.track, "edit": False, "max_requests": cfg.max_requests,
            "max_images": cfg.max_images, "request_cap": REQUEST_CAP, "hard_max_requests": cfg.hard_max_requests,
            "first_view": cfg.first_view, "max_batch": cfg.max_batch, "proposal_mask3d": cfg.proposal_mask3d,
            "mask3d_source": cfg.mask3d_source, "mask3d_cache": str(cfg.mask3d_cache) if cfg.mask3d_cache else None,
            "budget_profile": cfg.budget_profile, "keep_images": cfg.keep_images,
            "reasoning_effort": cfg.reasoning_effort, "max_completion_tokens": cfg.max_completion_tokens,
            "profile": cfg.profile, "data_profile": data_profile(cfg.profile), "harness": harness_info(),
            "tool_timeout_s": cfg.tool_timeout_s}


def missing_mask3d(items: list[BenchItem], cfg: BenchRunConfig) -> list[str]:
    """Neutral ids of the scenes among ``items`` without masks from ``cfg.mask3d_source`` (``own``: no cached masks;
    ``proposals``: neither a proposal file nor cached masks)."""
    from pcharness.segment.mask3d_proposals import load_source

    out = []
    seen: dict[str, Any] = {}
    kw = {"cache_root": cfg.mask3d_cache} if cfg.mask3d_cache else {}
    for t in {it.task.scene_ref["scene_id"]: it.task for it in items}.values():
        if cfg.mask3d_source == "proposals":
            p = proposals_path_of(t, cfg.profile)
            if p is not None and p.is_file():
                continue
        ref = dict(t.scene_ref, load_opts={"profile": cfg.profile} if cfg.profile else {})
        src = load_source(load_ref(ref, seen), cfg.proposal_mask3d, **kw)
        if not src.available:
            out.append(t.scene_ref["scene_id"])
    return sorted(out)


def _merge_tasks(path: Path, tasks: list[BenchTask]) -> None:
    old = read_tasks(path) if path.exists() else []
    by = {t.task_id: t for t in old}
    by.update({t.task_id: t for t in tasks})
    write_tasks(by.values(), path)


def _record_task_errors(exp_dir: Path, exp: str, cfg: BenchRunConfig, baseline: Baseline,
                        errors: list[dict[str, Any]], log: Callable[[str], None]) -> int:
    """Append a final ``task_error`` row for each deterministic task error whose key has no final row yet."""
    rows = latest_rows(exp_dir)
    n = 0
    for e in errors:
        r = rows.get(e["key"])
        if r is not None and r.get("status") in FINAL_STATUSES:
            continue
        append_result(exp_dir, {"exp": exp, "run_key": e["key"], "task_id": e.get("task_id"), "bench": e["bench"],
                                "item_id": str(e["id"]), "baseline": baseline.name, "track": baseline.track,
                                "llm": cfg.llm, "live": is_live(cfg.llm), "run_id": None, "run_dir": None,
                                "state": None, "outcome": "task_error", "reason": e["reason"], "error": e["reason"],
                                "status": "task_error", "wall_s": 0.0})
        n += 1
    if n:
        log(f"{n} task error(s) recorded as task_error rows (not run, not retried by default)")
    return n


def _usage_error(cfg: BenchRunConfig, dry_run: bool, worker_argv: list[str] | None,
                 llm_factory: Callable[..., Any] | None) -> str | None:
    if cfg.exp in RESERVED or "/" in cfg.exp or not cfg.exp:
        return f"bad experiment name {cfg.exp!r}"
    if not 1 <= int(cfg.max_requests) <= REQUEST_CAP:
        return f"--max-requests must be 1..{REQUEST_CAP}; got {cfg.max_requests}"
    if int(cfg.hard_max_requests) < int(cfg.max_requests):
        return f"--hard-max-requests must be >= --max-requests ({cfg.max_requests}); got {cfg.hard_max_requests}"
    if cfg.proposal_mask3d not in BASELINE_FOR:
        return f"--proposal-mask3d must be one of {sorted(BASELINE_FOR)}"
    if cfg.mask3d_source not in MASK3D_SOURCES:
        return f"--mask3d-source must be one of {MASK3D_SOURCES}; got {cfg.mask3d_source!r}"
    if not 1 <= int(cfg.max_batch) <= MAX_BATCH_LIMIT:
        return f"--max-batch must be 1..{MAX_BATCH_LIMIT}; got {cfg.max_batch}"
    if cfg.max_wait_h < 0:
        return f"--max-wait-h must be >= 0; got {cfg.max_wait_h}"
    if not 1 <= int(cfg.workers) <= MAX_WORKERS:
        return f"--workers must be 1..{MAX_WORKERS}; got {cfg.workers}"
    if cfg.workers > 1 and worker_argv is None and not dry_run:
        return "--workers > 1 needs the CLI arguments to start the workers (run through main())"
    if cfg.workers > 1 and llm_factory is not None:
        return "--workers > 1 cannot use an in-process llm_factory"
    return None


def run_bench(cfg: BenchRunConfig, items: list[BenchItem], *, confirm_calls: int | None = None,
              dry_run: bool = False, log: Callable[[str], None] = print, llm_factory: Callable[..., Any] | None = None,
              task_errors: list[dict[str, Any]] | None = None, worker_argv: list[str] | None = None) -> int:
    """Run ``items`` into ``<out_root>/<exp>/`` (module docstring). Returns the exit code. ``task_errors``: items
    left out by :func:`tasks_for` (recorded as ``task_error`` rows when the batch starts). ``worker_argv``: the CLI
    arguments, needed with ``cfg.workers > 1`` to start the worker processes (:func:`run_workers`)."""
    err = _usage_error(cfg, dry_run, worker_argv, llm_factory)
    if err:
        log(err)
        return 1
    is_worker = cfg.worker_keys is not None
    baseline = get_baseline(BASELINE_FOR[cfg.proposal_mask3d])
    exp_dir = Path(cfg.out_root) / cfg.exp
    want = _exp_config(cfg, baseline)
    old = read_experiment(exp_dir)
    if old and old.get("format") != FORMAT:
        log(f"{exp_dir}: not a benchmark experiment (format {old.get('format')!r}); use a new --exp")
        return 1
    diff = locked_mismatch(old, want, LOCKED, LOCKED_DEFAULTS)
    if diff:
        log(f"{exp_dir}: experiment.json differs in {diff} ({locked_diff_text(old, want, diff, LOCKED_DEFAULTS)}); "
            f"use a new --exp")
        return 1
    fe = BenchFrontend(cfg, baseline, exp_dir)
    todo = pending(items, exp_dir, cfg.retry_failed)
    if is_worker:
        mine = set(Path(cfg.worker_keys).read_text(encoding="utf-8").split())
        todo = [it for it in todo if it.key in mine]
    est = call_estimate(todo, lambda i: (fe.hard_max_requests(i), None))
    live = is_live(cfg.llm)
    per = Counter(it.task.bench for it in items)
    left = Counter(it.task.bench for it in todo)
    log(f"experiment {cfg.exp}: benchmark mode, baseline {baseline.name} (track {baseline.track}, edit off), llm "
        f"{cfg.llm}, first view {cfg.first_view}, max batch {cfg.max_batch}, {len(items)} items planned, "
        f"{len(items) - len(todo)} already finished, {len(todo)} to run")
    log(f"call estimate (worst case, sum of the hard request ceilings, {cfg.hard_max_requests}/item; model-visible "
        f"cap {cfg.max_requests}/item): {est}" + ("" if live else " (offline backend: 0 live calls)"))
    if live:
        log(retry_note(est, cfg.patient))
    if task_errors:
        log(f"{len(task_errors)} item(s) have deterministic task errors (recorded as task_error rows, not run)")
    code = budget_gate(cfg.exp, cfg.llm, cfg.budget_profile, est, log, approved_calls=confirm_calls)
    if code is not None:
        return code
    if cfg.proposal_mask3d != "off" and todo:
        missing = missing_mask3d(todo, cfg)
        if missing:
            what = ("have no cached masks of the own pipeline" if cfg.mask3d_source == "own" else
                    "have neither a proposal file nor cached masks")
            log(f"refusing to plan --proposal-mask3d {cfg.proposal_mask3d}: {len(missing)} scene(s) {what}: "
                + ", ".join(missing))
            return 1
    if dry_run:
        if cfg.workers > 1:
            log(f"would run {len(todo)} items in {min(cfg.workers, max(1, len(todo)))} worker processes")
        for b in parse_benches(sorted(per)):
            n_todo = [it for it in todo if it.task.bench == b]
            log(f"  {b:13s} {per[b]:5d} items, {left[b]:5d} to run, worst case "
                f"{sum(fe.hard_max_requests(i) for i in n_todo):6d} calls")
        log(f"  {'total':13s} {len(items):5d} items, {len(todo):5d} to run, worst case {est:6d} calls")
        return 0
    code = confirm_gate(cfg.llm, confirm_calls, est, log)
    if code is not None:
        return code
    if not todo:
        log("nothing to run")
        if is_worker:
            return 0
        if exp_dir.is_dir():
            if task_errors and (exp_dir / "experiment.json").exists():
                _record_task_errors(exp_dir, cfg.exp, cfg, baseline, task_errors, log)
            write_predictions(exp_dir)
        return 0
    loop_kw = dict(llm=cfg.llm, budget_profile=cfg.budget_profile, approved_calls=confirm_calls,
                   reasoning_effort=cfg.reasoning_effort, max_completion_tokens=cfg.max_completion_tokens,
                   keep_images=cfg.keep_images, log=log, llm_factory=llm_factory,
                   tool_timeout_s=cfg.tool_timeout_s or None, patient=cfg.patient, max_wait_h=cfg.max_wait_h)
    if is_worker:   # the parent wrote experiment.json, tasks.jsonl, the mock scripts and the task_error rows
        if cfg.llm == MOCK_BUILTIN:
            fe.llm_spec = f"mock:{exp_dir / 'mock_scripts'}"
        return episode_loop(cfg.exp, exp_dir, todo, fe, waiting_name=f"WAITING.{cfg.worker_tag or 'w'}.json",
                            **loop_kw)
    exp_dir.mkdir(parents=True, exist_ok=True)
    if old:
        want["benches"] = parse_benches(set(old.get("benches") or []) | set(want["benches"]))
    with exp_lock(exp_dir):
        write_experiment(exp_dir, {**old, **want} if old else {**want, "created": time.strftime("%Y-%m-%dT%H:%M:%S")})
    _merge_tasks(exp_dir / "tasks.jsonl", [it.task for it in items])
    if cfg.llm == MOCK_BUILTIN:
        fe.llm_spec = f"mock:{write_mock_scripts(exp_dir / 'mock_scripts')}"
    if task_errors:
        _record_task_errors(exp_dir, cfg.exp, cfg, baseline, task_errors, log)
    try:
        if cfg.workers > 1 and len(todo) > 1:
            return run_workers(cfg, todo, exp_dir, confirm_calls, worker_argv or [], log)
        return episode_loop(cfg.exp, exp_dir, todo, fe, **loop_kw)
    finally:
        counts = write_predictions(exp_dir)
        log(f"predictions: {exp_dir / PRED_DIR} ({sum(counts.values())} rows: "
            + ", ".join(f"{b} {n}" for b, n in counts.items()) + ")")


def run_workers(cfg: BenchRunConfig, todo: list[BenchItem], exp_dir: Path, confirm_calls: int | None,
                argv: list[str], log: Callable[[str], None] = print) -> int:
    """Run ``todo`` in ``min(cfg.workers, len(todo))`` worker processes.

    The pending items are dealt round-robin into ``<exp>/workers/<stamp>/w<k>.keys``; each worker is this CLI again
    with ``--worker-keys`` and ``--worker-tag``, in its own process session (a terminal Ctrl-C reaches only the
    parent, which forwards one SIGINT to every worker; SIGTERM likewise). The approved cap is split evenly: each worker
    gets ``--confirm-calls N // W`` as its own hard cap, so the invocation never charges more than N. Exit code: 130
    if any worker was interrupted, else 3 if any stopped resumably, else the largest worker code."""
    import signal
    import subprocess

    n = min(int(cfg.workers), len(todo))
    share = None if confirm_calls is None else int(confirm_calls) // n
    if share is not None and share < 1:
        log(f"--confirm-calls {confirm_calls} cannot be split over {n} workers")
        return 2
    wdir = exp_dir / "workers" / time.strftime("%Y%m%d-%H%M%S")
    k0 = 1
    while wdir.exists():
        wdir = wdir.with_name(f"{wdir.name.split('.')[0]}.{k0}")
        k0 += 1
    wdir.mkdir(parents=True)
    env = dict(os.environ)
    env.pop("PCH_SESSION_ID", None)
    procs: list[subprocess.Popen] = []
    log(f"parallel: {len(todo)} items in {n} worker processes"
        + (f", each with its own hard cap of {share} calls (--confirm-calls {confirm_calls} // {n})"
           if share is not None else "") + f"; worker key lists in {wdir}")

    def forward(signum: int, _frame: Any) -> None:
        for p in procs:
            if p.poll() is None:
                try:
                    p.send_signal(signal.SIGINT)
                except OSError:
                    pass

    old = {s: signal.signal(s, forward) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        for k in range(n):
            keys = wdir / f"w{k}.keys"
            keys.write_text("".join(it.key + "\n" for it in todo[k::n]), encoding="utf-8")
            args = [sys.executable, "-m", FRONT_END, *argv, "--workers", "1", "--worker-keys", str(keys),
                    "--worker-tag", f"w{k}"]
            if share is not None:
                args += ["--confirm-calls", str(share)]
            procs.append(subprocess.Popen(args, env=env, start_new_session=True))
        codes = [p.wait() for p in procs]
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    exp = read_experiment(exp_dir)
    log(f"parallel: worker exit codes {codes}; experiment calls_charged_total {exp.get('calls_charged_total')}")
    if EXIT_INTERRUPTED in codes:
        return EXIT_INTERRUPTED
    if 3 in codes:
        return 3
    return max(codes)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (module docstring)."""
    from pcharness.eval.bench.sample import subset_names

    ap = argparse.ArgumentParser(prog="python -m pcharness.eval.bench.run",
                                 description="Run benchmark items through the harness agent (resumable).")
    ap.add_argument("--exp", default=None, help="experiment name (directory under --out-root; optional with "
                                                 "--dry-run)")
    ap.add_argument("--bench", default="all", help="comma list of benchmarks, or 'all' (default)")
    sel = ap.add_mutually_exclusive_group(required=True)
    sel.add_argument("--subset", help=f"a shipped id list ({', '.join(subset_names())})")
    sel.add_argument("--sample", type=int, help="items per benchmark (seeded, stratified, whole groups)")
    sel.add_argument("--ids-file", help="JSONL rows {bench, id, ...}")
    ap.add_argument("--seed", type=int, default=0, help="sample seed")
    ap.add_argument("--scan2cap-min-iou", type=float, default=None,
                    help="Scan2Cap sample filter (default 0.5; negative: none)")
    ap.add_argument("--llm", default=None, help="an LLM route of configs/llm.yaml | mock:FILE_OR_DIR | mock:builtin | "
                                                "replay:EXP_DIR (optional with --dry-run)")
    ap.add_argument("--first-view", default=FRONT_END_FIRST_VIEW, choices=("default", "composite_a", "composite_b"),
                    help="o:0 image (default composite_a); locked per experiment")
    ap.add_argument("--max-batch", type=int, default=FRONT_END_MAX_BATCH, metavar="N",
                    help=f"actions per model reply, 1..{MAX_BATCH_LIMIT} (default {FRONT_END_MAX_BATCH}); locked")
    ap.add_argument("--max-requests", type=int, default=REQUEST_CAP,
                    help=f"per-question request cap, at most {REQUEST_CAP}")
    ap.add_argument("--max-images", type=int, default=MAX_IMAGES, help="per-episode image cap (default: none)")
    ap.add_argument("--hard-max-requests", type=int, default=HARD_REQUEST_CAP, metavar="N",
                    help=f"hidden ceiling of the soft request cap (default {HARD_REQUEST_CAP}); locked")
    ap.add_argument("--keep-images", type=int, default=None, metavar="K",
                    help="keep the images of the last K observations in context (default: all); locked")
    ap.add_argument("--proposal-mask3d", default="off", choices=sorted(BASELINE_FOR),
                    help="Mask3D masks as candidate.propose scale:'mask3d' (labels: with class names)")
    ap.add_argument("--mask3d-source", default="own", choices=MASK3D_SOURCES,
                    help="own: the harness's own Mask3D pipeline's cached masks (default); proposals: the Scan2Cap "
                         "Mask3D proposal files; locked")
    ap.add_argument("--mask3d-cache", default=None, help="Mask3D cache root (default outputs/cache/mask3d or "
                                                         "$PCH_MASK3D_CACHE)")
    ap.add_argument("--budget-profile", default=None, help="named session/day limit override (configs/llm.yaml; "
                                                            "live only)")
    add_robustness_args(ap)
    ap.add_argument("--workers", type=int, default=1, metavar="W",
                    help=f"run the pending items in W parallel worker processes, 1..{MAX_WORKERS} (default 1)")
    ap.add_argument("--worker-keys", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-tag", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--dry-run", action="store_true", help="print the plan and the call estimate only")
    ap.add_argument("--out-root", default=str(DEFAULT_ROOT))
    ap.add_argument("--profile", default=None, help="data profile (default: configs/data.yaml)")
    ap.add_argument("--effort", default="medium", help="reasoning_effort for live routes")
    ap.add_argument("--max-completion-tokens", type=int, default=16000)
    a = ap.parse_args(argv)
    if not a.dry_run and (a.exp is None or a.llm is None):
        ap.error("--exp and --llm are required unless --dry-run")
    llm = a.llm or MOCK_BUILTIN
    exp = a.exp or "dry-run"
    try:
        benches = parse_benches(a.bench)
        rows, rec = selection_rows(a.bench, sample_n=a.sample, seed=a.seed, ids_file=a.ids_file, subset=a.subset,
                                   profile=a.profile, scan2cap_min_iou=a.scan2cap_min_iou)
        bad: list[dict[str, Any]] = []
        tasks = tasks_for(rows, a.profile, errors=bad)
    except (KeyError, ValueError, FileNotFoundError) as e:
        print(f"selection: {e}", file=sys.stderr)
        return 1
    cfg = BenchRunConfig(exp=exp, llm=llm, selection=rec, benches=tuple(benches), out_root=Path(a.out_root),
                         max_requests=a.max_requests, max_images=a.max_images, first_view=a.first_view,
                         hard_max_requests=a.hard_max_requests, keep_images=a.keep_images, max_batch=a.max_batch,
                         proposal_mask3d=a.proposal_mask3d, mask3d_source=a.mask3d_source,
                         mask3d_cache=Path(a.mask3d_cache) if a.mask3d_cache else None,
                         budget_profile=a.budget_profile, retry_failed=a.retry_failed, reasoning_effort=a.effort,
                         max_completion_tokens=a.max_completion_tokens, profile=a.profile,
                         tool_timeout_s=a.tool_timeout_s, patient=not a.no_patient, max_wait_h=a.max_wait_h,
                         workers=a.workers, worker_keys=Path(a.worker_keys) if a.worker_keys else None,
                         worker_tag=a.worker_tag)
    tag = f"[{a.worker_tag}] " if a.worker_tag else ""
    if a.dry_run and a.llm is None:
        print("no --llm given: planning only", file=sys.stderr)
    return run_bench(cfg, [BenchItem(t) for t in tasks], confirm_calls=a.confirm_calls, dry_run=a.dry_run,
                     log=lambda m: print(tag + m, file=sys.stderr, flush=True), task_errors=bad,
                     worker_argv=list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["BASELINE_FOR", "FORMAT", "MAX_WORKERS", "MOCK_SCRIPTS", "BenchFrontend", "BenchItem", "BenchRunConfig",
           "PredRecord", "is_bench_experiment", "main", "prediction_records", "read_preds", "run_bench",
           "run_workers", "safe_name", "selection_rows", "tasks_for", "write_mock_scripts", "write_predictions",
           "write_preds"]
