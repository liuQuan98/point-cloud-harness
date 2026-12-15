"""Per-benchmark scoring: each benchmark's public metric, with scene-cluster bootstrap CIs.

Input: GT rows (the shared GT schema, one dict per item), predictions ``{id: row}`` (``{"id", "answer"}``, or for
grounding ``{"id", "point_indices", "point_groups"?}``) and a :class:`Context` (bootstrap size, a temporary folder
for the PTB tokenizer, a scene source for grounding, MSQA judge scores). Output: a :class:`BenchScore`.

=============  ==========================================================================================  ==========
bench          metrics (primary first)                                                                     source
=============  ==========================================================================================  ==========
scanqa         EM@1, EM-R@1, BLEU-1..4, ROUGE-L, METEOR, CIDEr                                             (1)
scan2cap       CIDEr@0.5, BLEU-4@0.5, METEOR@0.5, ROUGE-L@0.5                                              (2)
sqa3d          EM@1, EM-R@1                                                                                (3)
real3dqa       EM, EM-R                                                                                    (4)
msqa           GPT-score, EM-R, EM                                                                         (5)
relspatialqa   acc (group), EM-R, EM                                                                       (6)
absspatialqa   acc, EM-R, EM                                                                               (6)
pope           accuracy, precision, recall, F1, yes-ratio; all items and without ``label_suspect`` items   (7)
scanrefer      Acc@0.25, Acc@0.5                                                                           (8)
multi3drefer   F1@0.25, F1@0.5 (and per ``eval_type`` when the GT rows carry it)                           (9)
=============  ==========================================================================================  ==========

(1) ScanQA ``scripts/score.py`` (github.com/ATR-DBI/ScanQA): EM@1 = the top answer is one of the references;
    BLEU/ROUGE-L/METEOR/CIDEr on PTB-tokenised raw prediction and references. Free-form answers are compared after
    the SQA3D/LEO answer normalisation (:mod:`.text`), as LLM-based ScanQA evaluations do (LEO, Chat-Scene), which
    also define EM-R (refined EM).
(2) Chat-Scene ``utils/eval.py`` ``calc_scan2cap_score`` (github.com/ZzZZCHS/Chat-Scene), the protocol of the
    ``scan2cap_mask3d_val.json`` items: hypothesis ``"sos <caption> eos"`` when the item's proposal has IoU >= 0.5
    with the GT box, else ``"sos eos"``; references = the corpus captions (``"sos ... eos"``); PTB tokenizer;
    pycocoevalcap scorers. On the full split the protocol also scores every corpus object that has no item as
    ``"sos eos"``; a subset leaves unasked objects out.
(3) SQA3D ``LLM/eval_sqa3d_llm.py`` (github.com/SilongYong/SQA3D): normalised prediction equal to the (single)
    annotated answer; EM-R as defined by LEO for SQA3D (``evaluator/sqa3d_eval.py``). The LLM script's extra
    word-overlap leniency is not reported (it is not an exact-match metric).
(4) Real-3DQA ``evaluate_debiased_exact_match.py`` (github.com/xianzhengma/Real-3DQA): EM and EM_Refined.
(5) MSQA (github.com/MSR3D/MSR3D, ``evaluator/evaluate_msqa.py``): GPT-score = mean of ``(s - 1) / 4`` over items
    with the judge's 1-5 score ``s`` (:mod:`pcharness.eval.bench.judge`); EM-R = ``em1`` and EM = ``em1_strict`` of
    ``evaluator/utils.py`` against the first reference answer.
(6) ScanReQA ``evaluate/em_acc_recall.py`` (github.com/EmbodiedCity/ScanReQA.code): RelSpatialQA ``acc`` = share of
    question groups (``question_id[:-2]``) whose every item is EM-R correct (``_eval_acc_recall``; its ``recall``
    needs ScanQA predictions for the source questions and is not reported), per-item EM/EM-R
    (``_eval_from_result_legacy``); AbsSpatialQA ``acc`` = lower-cased prediction equals the answer letter
    (``_eval_abs_spatial_acc``).
(7) POPE ``evaluate.py`` (github.com/RUCAIBox/POPE), followed by 3D-POPE (3D-GRAND, github.com/sled-group/3D-GRAND):
    yes = positive. Also reported per sampling type (random / popular / adversarial).
(8) ScanRefer ``lib/eval_helper.py`` (github.com/daveredrum/ScanRefer); boxes in :mod:`.boxes`.
(9) Multi3DRefer ``m3drefclip/evaluation/multi3drefer_evaluator.py`` (github.com/3dlg-hcvc/multi3drefer).

CIDEr's IDF comes from the scored items, so the CIDEr of a subset is not comparable with full-split CIDEr.
"""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np

from pcharness.eval.bench.metrics import boxes, coco, text
from pcharness.eval.bench.metrics.bootstrap import N_BOOT, SEED, Resampler, base_scene, ci

BENCHES: tuple[str, ...] = ("scanqa", "scan2cap", "sqa3d", "real3dqa", "msqa", "relspatialqa", "absspatialqa",
                            "pope", "scanrefer", "multi3drefer")
REFER: tuple[str, ...] = ("scanrefer", "multi3drefer")
CIDER_SUBSET_NOTE = "subset CIDEr: IDF from the scored items, not comparable with full-split CIDEr"
POPE_TYPES = ("random", "popular", "adversarial")


class SceneSource(Protocol):
    """Aligned points and per-point instance ids (aggregation ``objectId``, -1 = none) of a ScanNet scan."""

    def get(self, scan: str) -> tuple[np.ndarray, np.ndarray]: ...


@dataclass
class Context:
    """Grading context. ``subset``: True when the graded items are a subset of the split (CIDEr note; Scan2Cap
    leaves unasked corpus objects out). ``judge_scores``: MSQA ``{id: score 1-5 or None}`` or None (not judged).
    ``scan2cap_corpus``: ``{"<scan>|<object id>": [captions]}`` for full-split Scan2Cap, or None."""

    n_boot: int = N_BOOT
    seed: int = SEED
    tmp_dir: str | os.PathLike | None = None
    scenes: SceneSource | None = None
    judge_scores: dict[str, int | None] | None = None
    judge_label: str | None = None
    subset: bool = True
    scan2cap_corpus: dict[str, list[str]] | None = None


@dataclass
class Metric:
    name: str
    value: float | None
    ci: list[float] | None
    n_units: int
    unit: str = "item"
    primary: bool = False
    note: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"value": self.value, "ci95": self.ci, "n_units": self.n_units, "unit": self.unit,
                "primary": self.primary, "note": self.note}


@dataclass
class BenchScore:
    bench: str
    n_items: int
    n_scenes: int
    metrics: list[Metric] = field(default_factory=list)
    tables: dict[str, Any] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def metric(self, name: str) -> Metric:
        return next(m for m in self.metrics if m.name == name)

    def as_dict(self) -> dict[str, Any]:
        return {"n_items": self.n_items, "n_scenes": self.n_scenes,
                "primary": next((m.name for m in self.metrics if m.primary), None),
                "metrics": {m.name: m.as_dict() for m in self.metrics}, "tables": self.tables,
                "counts": self.counts, "notes": self.notes}


# ---------------------------------------------------------------------------------------------- helpers
def pred_answer(row: dict[str, Any] | None) -> str:
    """The answer text of a prediction row (``answer``, or ``prediction.answer``); ``""`` when absent."""
    if not row:
        return ""
    a = row.get("answer")
    if a is None and isinstance(row.get("prediction"), dict):
        a = row["prediction"].get("answer")
    return a if isinstance(a, str) else ""


class _Builder:
    """Collects metrics of one benchmark over one set of units."""

    def __init__(self, ctx: Context, out: BenchScore) -> None:
        self.ctx, self.out = ctx, out

    def add(self, name: str, clusters: list[str], stats: Any, agg: str = "ratio", *, unit: str = "item",
            primary: bool = False, note: str | None = None, ci_ok: bool = True) -> Metric:
        n = len(clusters)
        if n == 0:
            m = Metric(name, None, None, 0, unit, primary, note or "no units")
        else:
            rs = Resampler(clusters, self.ctx.n_boot if ci_ok else 0, self.ctx.seed)
            pt, boots = rs.boot(stats, agg)
            m = Metric(name, None if not np.isfinite(pt) else pt, ci(boots) if ci_ok else None, n, unit, primary,
                       note)
        self.out.metrics.append(m)
        return m

    def point(self, name: str, value: float | None, n: int, *, primary: bool = False, note: str | None = None,
              unit: str = "item") -> Metric:
        m = Metric(name, value, None, n, unit, primary, note)
        self.out.metrics.append(m)
        return m


def _ratio(values: list[float]) -> np.ndarray:
    return np.column_stack([np.asarray(values, float), np.ones(len(values))]) if values else np.zeros((0, 2))


def _new(bench: str, rows: list[dict[str, Any]]) -> tuple[BenchScore, list[str]]:
    clusters = [base_scene(str(r.get("scene", ""))) for r in rows]
    return BenchScore(bench, len(rows), len(set(clusters))), clusters


def _count_empty(out: BenchScore, rows, preds) -> list[str]:
    texts = [pred_answer(preds.get(str(r["id"]))) for r in rows]
    out.counts["n_missing_pred"] = sum(1 for r in rows if str(r["id"]) not in preds)
    out.counts["n_empty_pred"] = sum(1 for t in texts if not t.strip())
    return texts


# ---------------------------------------------------------------------------------------------- QA benches
def _em_metrics(b: _Builder, clusters, pairs, names=("EM", "EM-R"), primary_first=True) -> None:
    b.add(names[0], clusters, _ratio([p[0] for p in pairs]), primary=primary_first)
    b.add(names[1], clusters, _ratio([p[1] for p in pairs]))


def _caption_metrics(b: _Builder, clusters: list[str], ref_toks: list[list[str]], hyp_toks: list[str],
                     names: dict[str, str], primary: str, note_cider: str | None) -> None:
    """BLEU-n / ROUGE-L / METEOR / CIDEr in the order of ``names`` (internal key -> reported name)."""
    bleu = np.array([coco.bleu_stats(h, r) for h, r in zip(hyp_toks, ref_toks)]).reshape(-1, 10)
    for key, name in names.items():
        is_p = key == primary
        if key.startswith("bleu"):
            b.add(name, clusters, bleu, key, primary=is_p)
        elif key == "rouge":
            b.add(name, clusters, _ratio(coco.rouge_l_scores(ref_toks, hyp_toks)), primary=is_p)
        elif key == "meteor":
            b.point(name, coco.meteor_score(ref_toks, hyp_toks), len(hyp_toks), primary=is_p,
                    note="corpus METEOR (from aggregate statistics): no CI")
        elif key == "cider":
            b.add(name, clusters, coco.CiderStats(coco.CiderRefs(ref_toks), hyp_toks), "cider", primary=is_p,
                  note=note_cider)


def score_scanqa(rows, preds, ctx: Context) -> BenchScore:
    out, cl = _new("scanqa", rows)
    texts = _count_empty(out, rows, preds)
    b = _Builder(ctx, out)
    pairs = [text.em_pair(t, r["answers"]) for t, r in zip(texts, rows)]
    _em_metrics(b, cl, pairs, ("EM@1", "EM-R@1"))
    ok, why = coco.coco_available()
    if not ok:
        out.notes.append(f"caption metrics not computed: {why}")
        return out
    caps = {}
    for k, (t, r) in enumerate(zip(texts, rows)):
        caps[f"r{k}"] = [a.replace("\n", " ").strip() for a in r["answers"]]
        caps[f"h{k}"] = [t]
    tok = coco.ptb_tokenize(caps, ctx.tmp_dir)
    refs = [tok[f"r{k}"] for k in range(len(rows))]
    hyps = [(tok[f"h{k}"] or [""])[0] for k in range(len(rows))]
    _caption_metrics(b, cl, refs, hyps, {"bleu1": "BLEU-1", "bleu2": "BLEU-2", "bleu3": "BLEU-3", "bleu4": "BLEU-4",
                                         "rouge": "ROUGE-L", "meteor": "METEOR", "cider": "CIDEr"},
                     primary="", note_cider=CIDER_SUBSET_NOTE if ctx.subset else None)
    return out


def score_sqa3d(rows, preds, ctx: Context) -> BenchScore:
    out, cl = _new("sqa3d", rows)
    texts = _count_empty(out, rows, preds)
    pairs = [text.em_pair(t, r["answers"][:1]) for t, r in zip(texts, rows)]
    _em_metrics(_Builder(ctx, out), cl, pairs, ("EM@1", "EM-R@1"))
    return out


def score_real3dqa(rows, preds, ctx: Context) -> BenchScore:
    out, cl = _new("real3dqa", rows)
    texts = _count_empty(out, rows, preds)
    pairs = [text.em_pair(t, r["answers"]) for t, r in zip(texts, rows)]
    _em_metrics(_Builder(ctx, out), cl, pairs, ("EM", "EM-R"))
    return out


def score_msqa(rows, preds, ctx: Context) -> BenchScore:
    out, cl = _new("msqa", rows)
    texts = _count_empty(out, rows, preds)
    b = _Builder(ctx, out)
    pairs = [text.em_pair(t, r["answers"][:1]) for t, r in zip(texts, rows)]
    js = ctx.judge_scores
    if js is None:
        b.point("GPT-score", None, len(rows), primary=True, note="pending: no judge scores (run with --judge-*)")
    else:
        vals, missing, odd = [], 0, 0
        for r in rows:
            s = js.get(str(r["id"]))
            if s is None:
                missing += 1
                s = 1                      # an unscored item counts as the lowest score
            elif not 1 <= s <= 5:
                odd += 1
            vals.append((s - 1) / 4)
        out.counts["n_judge_unscored"] = missing
        out.counts["n_judge_out_of_range"] = odd
        note = ctx.judge_label
        if missing:
            note = f"{note}; {missing} item(s) without a parsable score counted as 1"
        b.add("GPT-score", cl, _ratio(vals), primary=True, note=note)
    b.add("EM-R", cl, _ratio([p[1] for p in pairs]))
    b.add("EM", cl, _ratio([p[0] for p in pairs]))
    return out


def score_relspatialqa(rows, preds, ctx: Context) -> BenchScore:
    out, cl = _new("relspatialqa", rows)
    texts = _count_empty(out, rows, preds)
    b = _Builder(ctx, out)
    pairs = [text.em_pair(t, r["answers"], clean=text.clean_answer_scanreqa) for t, r in zip(texts, rows)]
    groups: dict[str, list[int]] = defaultdict(list)
    for k, r in enumerate(rows):
        groups[str(r.get("group") or str(r["id"])[:-2])].append(k)
    keys = sorted(groups)
    g_ok = [float(all(pairs[k][1] for k in groups[g])) for g in keys]
    b.add("acc", [cl[groups[g][0]] for g in keys], _ratio(g_ok), unit="group", primary=True,
          note="group accuracy: every question of the group EM-R correct")
    b.add("EM-R", cl, _ratio([p[1] for p in pairs]))
    b.add("EM", cl, _ratio([p[0] for p in pairs]))
    out.counts["n_groups"] = len(keys)
    return out


def score_absspatialqa(rows, preds, ctx: Context) -> BenchScore:
    out, cl = _new("absspatialqa", rows)
    texts = _count_empty(out, rows, preds)
    b = _Builder(ctx, out)
    letters = [str(r.get("answer_letter") or r["answers"][0]) for r in rows]
    b.add("acc", cl, _ratio([float(text.abs_choice_correct(t, L)) for t, L in zip(texts, letters)]), primary=True)
    pairs = [text.em_pair(t, [L], clean=text.clean_answer_scanreqa) for t, L in zip(texts, letters)]
    b.add("EM-R", cl, _ratio([p[1] for p in pairs]))
    b.add("EM", cl, _ratio([p[0] for p in pairs]))
    return out


def score_pope(rows, preds, ctx: Context) -> BenchScore:
    out, cl = _new("pope", rows)
    texts = _count_empty(out, rows, preds)
    b = _Builder(ctx, out)
    conf = []
    for t, r in zip(texts, rows):
        p = text.pope_parse(t) == "yes"
        y = str(r.get("label") or r["answers"][0]).strip().lower() != "no"
        conf.append([float(p and y), float(p and not y), float(not p and not y), float(not p and y)])
    conf = np.asarray(conf).reshape(-1, 4)
    names = (("accuracy", "pope_acc"), ("precision", "pope_precision"), ("recall", "pope_recall"),
             ("F1", "pope_f1"), ("yes-ratio", "pope_yes"))
    clean = [k for k, r in enumerate(rows) if not r.get("label_suspect")]
    for suffix, keep in (("", list(range(len(rows)))), (" (clean)", clean)):
        for j, (name, agg) in enumerate(names):
            note = "without label_suspect items" if suffix and j == 0 else None
            b.add(name + suffix, [cl[k] for k in keep], conf[keep], agg, primary=(not suffix and j == 0), note=note)
    table = {}
    subsets = [("all", list(range(len(rows)))), ("clean", clean)]
    subsets += [(t, [k for k, r in enumerate(rows) if r.get("type") == t]) for t in POPE_TYPES]
    from pcharness.eval.bench.metrics.bootstrap import AGG
    for name, keep in subsets:
        if not keep:
            continue
        s = conf[keep].sum(0)
        table[name] = {"n": len(keep), "TP": int(s[0]), "FP": int(s[1]), "TN": int(s[2]), "FN": int(s[3]),
                       **{n: _f(AGG[a](s)) for n, a in names}}
    out.tables["confusion"] = table
    out.counts["n_label_suspect"] = len(rows) - len(clean)
    return out


def _f(x) -> float | None:
    x = float(x)
    return x if np.isfinite(x) else None


# ---------------------------------------------------------------------------------------------- captioning
def _sos(c: str) -> str:
    c = c.replace("\n", " ").strip()
    return c if c.startswith("sos ") and c.endswith(" eos") else f"sos {c} eos"


def score_scan2cap(rows, preds, ctx: Context) -> BenchScore:
    out, cl = _new("scan2cap", rows)
    texts = _count_empty(out, rows, preds)
    b = _Builder(ctx, out)
    ok, why = coco.coco_available()
    if not ok:
        out.notes.append(f"caption metrics not computed: {why}")
        for n in ("CIDEr@0.5", "BLEU-4@0.5", "METEOR@0.5", "ROUGE-L@0.5"):
            b.point(n, None, len(rows), primary=n == "CIDEr@0.5", note="pending: " + why)
        return out
    keys = [f"{r['scene']}|{r['object_id']}" for r in rows]
    caps: dict[str, list[str]] = {}
    hits = 0
    for k, (t, r) in enumerate(zip(texts, rows)):
        hit = float(r.get("iou") or 0.0) >= 0.5
        hits += hit
        caps[f"h{k}"] = [f"sos {t} eos".replace("\n", " ") if hit else "sos eos"]
        caps[f"r{k}"] = [_sos(c) for c in r["ref_captions"]]
    extra: list[str] = []
    if not ctx.subset and ctx.scan2cap_corpus:
        extra = sorted(set(ctx.scan2cap_corpus) - set(keys))
        for j, key in enumerate(extra):
            caps[f"xh{j}"] = ["sos eos"]
            caps[f"xr{j}"] = [_sos(c) for c in ctx.scan2cap_corpus[key]]
    tok = coco.ptb_tokenize(caps, ctx.tmp_dir)
    refs = [tok[f"r{k}"] for k in range(len(rows))] + [tok[f"xr{j}"] for j in range(len(extra))]
    hyps = [(tok[f"h{k}"] or [""])[0] for k in range(len(rows))] + [(tok[f"xh{j}"] or [""])[0]
                                                                    for j in range(len(extra))]
    clusters = cl + [base_scene(k.split("|")[0]) for k in extra]
    _caption_metrics(b, clusters, refs, hyps, {"cider": "CIDEr@0.5", "bleu4": "BLEU-4@0.5", "meteor": "METEOR@0.5",
                                               "rouge": "ROUGE-L@0.5"},
                     primary="cider", note_cider=CIDER_SUBSET_NOTE if ctx.subset else None)
    out.counts["n_iou_ge_0.5"] = int(hits)
    out.counts["n_unasked_corpus_objects"] = len(extra)
    if ctx.subset:
        out.notes.append("subset: corpus objects without an item are left out")
    elif not extra:
        out.notes.append("full split without a corpus file: corpus objects without an item are not scored")
    return out


# ---------------------------------------------------------------------------------------------- grounding
def pred_groups(row: dict[str, Any] | None) -> list[list[int]]:
    """Predicted objects of a grounding prediction: ``point_groups`` when present (one list per grounded object),
    else one group of ``point_indices`` (none when empty)."""
    if not row:
        return []
    g = row.get("point_groups")
    if isinstance(g, list) and all(isinstance(x, list) for x in g):
        return [list(map(int, x)) for x in g if len(x) > 0]
    idx = row.get("point_indices") or []
    return [list(map(int, idx))] if len(idx) > 0 else []


def _scene(ctx: Context, scan: str):
    if ctx.scenes is None:
        raise RuntimeError("grounding metrics need a scene source (aligned ScanNet points and instance ids)")
    return ctx.scenes.get(scan)


def score_scanrefer(rows, preds, ctx: Context) -> BenchScore:
    out, cl = _new("scanrefer", rows)
    b = _Builder(ctx, out)
    hits, bad_idx, no_gt, empty = [], 0, 0, 0
    for r in rows:
        xyz, inst = _scene(ctx, str(r["scene"]))
        row = preds.get(str(r["id"]))
        idx = list((row or {}).get("point_indices") or [])
        empty += not idx
        pbox, nb = boxes.points_box(xyz, idx)
        bad_idx += nb
        gbox = boxes.object_box(xyz, inst, int(r["object_ids"][0]))
        no_gt += gbox is None
        hits.append(boxes.acc_at(boxes.aabb_iou(pbox, gbox, float32=False)))
    h = np.asarray(hits, float).reshape(-1, 2)
    b.add("Acc@0.25", cl, _ratio(list(h[:, 0])), primary=True)
    b.add("Acc@0.5", cl, _ratio(list(h[:, 1])))
    out.counts.update(n_missing_pred=sum(1 for r in rows if str(r["id"]) not in preds), n_empty_pred=empty,
                      n_out_of_range_indices=bad_idx, n_gt_object_not_found=no_gt)
    return out


def score_multi3drefer(rows, preds, ctx: Context) -> BenchScore:
    out, cl = _new("multi3drefer", rows)
    b = _Builder(ctx, out)
    f1s, bad_idx, no_gt, n_groups, used_groups = [], 0, 0, Counter(), 0
    for r in rows:
        xyz, inst = _scene(ctx, str(r["scene"]))
        row = preds.get(str(r["id"]))
        used_groups += bool(row and isinstance(row.get("point_groups"), list))
        pboxes = []
        for g in pred_groups(row):
            bx, nb = boxes.points_box(xyz, g)
            bad_idx += nb
            if bx is not None:
                pboxes.append(bx)
        n_groups[len(pboxes)] += 1
        gboxes = []
        for oid in r.get("object_ids") or []:
            bx = boxes.object_box(xyz, inst, int(oid))
            if bx is None:
                no_gt += 1
            else:
                gboxes.append(bx)
        f1s.append(boxes.f1_at(pboxes, gboxes))
    f = np.asarray(f1s, float).reshape(-1, 2)
    b.add("F1@0.25", cl, _ratio(list(f[:, 0])), primary=True)
    b.add("F1@0.5", cl, _ratio(list(f[:, 1])))
    types = [r.get("eval_type") for r in rows]
    if any(types):
        table = {}
        for t in ("zt_w_d", "zt_wo_d", "st_w_d", "st_wo_d", "mt"):
            keep = [k for k, x in enumerate(types) if x == t]
            if keep:
                table[t] = {"n": len(keep), "F1@0.25": float(f[keep, 0].mean()), "F1@0.5": float(f[keep, 1].mean())}
        out.tables["by_eval_type"] = table
    out.counts.update(n_missing_pred=sum(1 for r in rows if str(r["id"]) not in preds),
                      n_pred_with_point_groups=used_groups, n_out_of_range_indices=bad_idx,
                      n_gt_object_not_found=no_gt,
                      **{f"n_pred_boxes_{k}": v for k, v in sorted(n_groups.items())})
    return out


SCORERS: dict[str, Callable[[list[dict], dict[str, dict], Context], BenchScore]] = {
    "scanqa": score_scanqa, "scan2cap": score_scan2cap, "sqa3d": score_sqa3d, "real3dqa": score_real3dqa,
    "msqa": score_msqa, "relspatialqa": score_relspatialqa, "absspatialqa": score_absspatialqa, "pope": score_pope,
    "scanrefer": score_scanrefer, "multi3drefer": score_multi3drefer}


def score_bench(bench: str, rows: list[dict[str, Any]], preds: dict[str, dict[str, Any]], ctx: Context) -> BenchScore:
    """Score one benchmark (see the module docstring)."""
    if bench not in SCORERS:
        raise ValueError(f"unknown benchmark {bench!r}; expected one of {BENCHES}")
    return SCORERS[bench](rows, {str(k): v for k, v in preds.items()}, ctx)


__all__ = ["BENCHES", "BenchScore", "CIDER_SUBSET_NOTE", "Context", "Metric", "REFER", "SCORERS", "SceneSource",
           "pred_answer", "pred_groups", "score_bench"]
