"""Benchmark report: ``scores.json`` (machine-readable) and ``report.md`` from the grader's results. Eval only.

Per benchmark: every metric with its 95% scene-cluster bootstrap CI, the number of units (items, or question groups
for RelSpatialQA's group accuracy), items and base scenes; then the 3D-POPE confusion table (all items, without
``label_suspect`` items, per sampling type), Multi3DRefer per ``eval_type`` when available, prediction counts and
the public source of each metric. Only aggregates are written: no per-item rows, no references.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pcharness.eval.bench.metrics.benches import BENCHES

TITLES = {"scanqa": "ScanQA", "scan2cap": "Scan2Cap", "sqa3d": "SQA3D", "real3dqa": "Real-3DQA", "msqa": "MSQA",
          "relspatialqa": "RelSpatialQA", "absspatialqa": "AbsSpatialQA", "pope": "3D-POPE", "scanrefer": "ScanRefer",
          "multi3drefer": "Multi3DRefer"}
SOURCES = {
    "scanqa": "ScanQA `scripts/score.py` (github.com/ATR-DBI/ScanQA); answer normalisation and EM-R of SQA3D/LEO",
    "scan2cap": "Chat-Scene `utils/eval.py` `calc_scan2cap_score` (github.com/ZzZZCHS/Chat-Scene)",
    "sqa3d": "SQA3D `LLM/eval_sqa3d_llm.py` (github.com/SilongYong/SQA3D); EM-R of LEO `evaluator/sqa3d_eval.py`",
    "real3dqa": "Real-3DQA `evaluate_debiased_exact_match.py` (github.com/xianzhengma/Real-3DQA)",
    "msqa": "MSQA `evaluator/evaluate_msqa.py`, `evaluator/utils.py` (github.com/MSR3D/MSR3D); judge prompt: "
            "arXiv 2409.02389, Appendix B.1.1",
    "relspatialqa": "ScanReQA `evaluate/em_acc_recall.py` (github.com/EmbodiedCity/ScanReQA.code)",
    "absspatialqa": "ScanReQA `evaluate/em_acc_recall.py` (github.com/EmbodiedCity/ScanReQA.code)",
    "pope": "POPE `evaluate.py` (github.com/RUCAIBox/POPE), as used by 3D-POPE (github.com/sled-group/3D-GRAND)",
    "scanrefer": "ScanRefer `lib/eval_helper.py` (github.com/daveredrum/ScanRefer)",
    "multi3drefer": "Multi3DRefer `m3drefclip/evaluation/multi3drefer_evaluator.py` "
                    "(github.com/3dlg-hcvc/multi3drefer)"}


def _pct(v: float | None) -> str:
    return "-" if v is None else f"{100 * v:.1f}"


def _ci(c: list[float] | None) -> str:
    return "" if not c else f"[{100 * c[0]:.1f}, {100 * c[1]:.1f}]"


def render_markdown(scores: dict[str, Any]) -> str:
    meta = scores.get("meta", {})
    L = ["# Benchmark report", ""]
    if meta.get("title"):
        L += [f"- System: {meta['title']}"]
    L += [f"- Items: {meta.get('selection', 'full split')}",
          f"- CIs: 95% percentile bootstrap over base scenes (`sceneXXXX`), {meta.get('n_boot', 10000)} resamples, "
          f"seed {meta.get('seed', 0)}. Values x100.",
          "- Each metric follows the benchmark's public evaluation code (sources below)."]
    if meta.get("judge"):
        L += [f"- MSQA judge: {meta['judge']}"]
    if meta.get("pycocoevalcap"):
        L += [f"- Caption metrics: pycocoevalcap {meta['pycocoevalcap']} (PTB tokenizer, Java)"]
    L += ["", "## Scores", "", "| bench | metric | value | 95% CI | units | items | scenes | note |",
          "|---|---|---:|---|---:|---:|---:|---|"]
    benches = scores.get("benches", {})
    for b in BENCHES:
        if b not in benches:
            continue
        s = benches[b]
        for name, m in s["metrics"].items():
            nm = f"**{name}**" if m.get("primary") else name
            units = m["n_units"] if m.get("unit", "item") == "item" else f"{m['n_units']} {m['unit']}s"
            L.append(f"| {TITLES[b]} | {nm} | {_pct(m['value'])} | {_ci(m.get('ci95'))} | {units} | {s['n_items']} "
                     f"| {s['n_scenes']} | {m.get('note') or ''} |")
    if "pope" in benches and benches["pope"].get("tables", {}).get("confusion"):
        L += ["", "## 3D-POPE confusion (yes = positive)", "",
              "| subset | n | TP | FP | TN | FN | accuracy | precision | recall | F1 | yes-ratio |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for k, t in benches["pope"]["tables"]["confusion"].items():
            name = {"clean": "without label_suspect"}.get(k, k)
            L.append(f"| {name} | {t['n']} | {t['TP']} | {t['FP']} | {t['TN']} | {t['FN']} | {_pct(t['accuracy'])} | "
                     f"{_pct(t['precision'])} | {_pct(t['recall'])} | {_pct(t['F1'])} | {_pct(t['yes-ratio'])} |")
    if "multi3drefer" in benches and benches["multi3drefer"].get("tables", {}).get("by_eval_type"):
        L += ["", "## Multi3DRefer by eval_type", "", "| eval_type | n | F1@0.25 | F1@0.5 |", "|---|---:|---:|---:|"]
        for k, t in benches["multi3drefer"]["tables"]["by_eval_type"].items():
            L.append(f"| {k} | {t['n']} | {_pct(t['F1@0.25'])} | {_pct(t['F1@0.5'])} |")
    L += ["", "## Counts and notes", ""]
    for b in BENCHES:
        if b not in benches:
            continue
        c = benches[b].get("counts") or {}
        notes = benches[b].get("notes") or []
        parts = [f"{k} {v}" for k, v in c.items()]
        L.append(f"- {TITLES[b]}: " + (", ".join(parts) if parts else "-") + ("; " + "; ".join(notes) if notes else ""))
    L += ["", "## Metric sources", ""]
    for b in BENCHES:
        if b in benches:
            L.append(f"- {TITLES[b]}: {SOURCES[b]}")
    L += ["", "CIDEr's IDF comes from the scored items: CIDEr of a subset is not comparable with full-split CIDEr.", ""]
    return "\n".join(L)


def write(out_dir: str | os.PathLike, scores: dict[str, Any]) -> tuple[Path, Path]:
    """Write ``scores.json`` and ``report.md`` into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pj, pm = out / "scores.json", out / "report.md"
    pj.write_text(json.dumps(scores, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    pm.write_text(render_markdown(scores), encoding="utf-8")
    return pj, pm


__all__ = ["SOURCES", "TITLES", "render_markdown", "write"]
