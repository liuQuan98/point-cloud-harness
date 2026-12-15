"""Ground truth and per-item verdicts of benchmark episodes for the GUI's "Show ground truth" toggle.

The GUI never imports ``pcharness.eval``; it runs this module as a **separate process** and reads one JSON object
from stdout::

    python -m pcharness.eval.bench.gui_truth truth   --task-file T --task-id ID --private DIR [--run RUN_DIR]
    python -m pcharness.eval.bench.gui_truth verdict --task-file T --task-id ID --private DIR --run RUN_DIR

- ``--task-file``: a benchmark experiment's ``tasks.jsonl`` (:class:`~pcharness.eval.bench.tasks.BenchTask`
  records); the record names the benchmark and the item.
- ``--private``: where the ground-truth rows are: a folder with ``<bench>.jsonl`` rows (written by
  ``python -m pcharness.eval.bench.loaders --write-gt DIR``) or with a ``gt/`` subfolder holding them; otherwise the
  rows are read from the original benchmark files of the data configuration (``configs/data.yaml``).
- ``truth``: ``{"task_id", "family": <bench>, "answer", "accept_rules", "gt_box": null, "roles"}``. ``answer`` is the
  list of reference answers (captions: the reference captions; referring items: null). ``roles`` holds the point ids
  of the referred objects (``{"target": [[ids], ...]}``) when the ScanNet scan is available, else ``{}``.
- ``verdict``: the item graded on its own with the benchmark's metric (:func:`item_verdict`), plus
  ``verdict_text`` in plain words. Corpus-level caption metrics (Scan2Cap CIDEr etc.) have no per-item verdict.
- Errors: ``{"error": "..."}`` and exit code 1.

The result goes only to the GUI process's display layer; it never enters the engine, the agent, a prompt, an event or
a run dir. Nothing is written.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

#: Outcomes of a run that did not finish normally (no verdict).
INFRA_OUTCOMES = ("cancelled", "incomplete", "failed", "budget_refused", "tool_timeout")


def find_task(task_file: str | Path, task_id: str) -> dict[str, Any]:
    """The task record ``task_id`` of a benchmark ``tasks.jsonl``. Raises KeyError."""
    with open(task_file, encoding="utf-8") as f:
        for line in f:
            if task_id in line and line.strip():
                d = json.loads(line)
                if d.get("task_id") == task_id:
                    if "bench" not in d or "item_id" not in d:
                        raise KeyError(f"task {task_id!r} in {task_file} is not a benchmark task record")
                    return d
    raise KeyError(f"task {task_id!r} not in {task_file}")


def gt_row(bench: str, item_id: str, private_dir: str | Path | None = None,
           profile: str | None = None) -> dict[str, Any]:
    """The ground-truth row of one item (see ``--private`` in the module docstring). Raises KeyError."""
    from pcharness.eval.bench.loaders import gt_rows, read_gt

    rows = None
    if private_dir is not None:
        for d in (Path(private_dir), Path(private_dir) / "gt"):
            if (d / f"{bench}.jsonl").is_file():
                rows = read_gt(d, bench)
                break
    if rows is None:
        rows = gt_rows(bench, profile)
    for r in rows:
        if str(r["id"]) == str(item_id):
            return r
    raise KeyError(f"no ground truth for {bench}/{item_id}")


def object_ids_of(bench: str, row: dict[str, Any]) -> list[int]:
    """The aggregation object ids an item refers to (referring items; captions: the described object)."""
    if bench in ("scanrefer", "multi3drefer"):
        return [int(o) for o in row.get("object_ids") or []]
    if bench == "scan2cap" and row.get("object_id") is not None:
        return [int(row["object_id"])]
    return []


def roles_of(bench: str, row: dict[str, Any], profile: str | None = None) -> tuple[dict[str, list[list[int]]], str]:
    """``({"target": [[point ids], ...]}, note)``: the referred objects' points (vertex rows of the aligned scan),
    or ``({}, why)`` when the item refers to no object or the scan is not available."""
    oids = object_ids_of(bench, row)
    if not oids:
        return {}, ""
    try:
        from pcharness.eval.bench.gt import load_scannet_vertex_gt

        v = load_scannet_vertex_gt(str(row["scene"]), profile)
    except Exception as e:  # noqa: BLE001  (the answer text still shows)
        return {}, f"object points unavailable: {type(e).__name__}: {e}"[:300]
    return {"target": [[int(i) for i in v.object_rows(o)] for o in oids]}, ""


def truth(task_file: str, task_id: str, private_dir: str | None, profile: str | None = None) -> dict[str, Any]:
    """The ground truth of one benchmark task for display (module docstring)."""
    t = find_task(task_file, task_id)
    bench, item = str(t["bench"]), str(t["item_id"])
    row = gt_row(bench, item, private_dir, profile)
    if bench in ("scanrefer", "multi3drefer"):
        answer = None if row.get("object_ids") else ["no object matches the description"]
    elif bench == "scan2cap":
        answer = [str(c) for c in row.get("ref_captions") or []]
    elif bench == "absspatialqa" and row.get("answer_letter"):
        answer = [str(row["answer_letter"])]
    elif bench == "pope":
        answer = [str(row.get("label") or (row.get("answers") or [""])[0])]
    else:
        answer = [str(a) for a in row.get("answers") or []]
    roles, note = roles_of(bench, row, profile)
    rules: dict[str, Any] = {"metric": METRIC.get(bench, "")}
    if row.get("label_suspect"):
        rules["label_suspect"] = True
    if note:
        rules["note"] = note
    return {"task_id": task_id, "family": bench, "answer": answer, "accept_rules": rules, "gt_box": None,
            "roles": roles}


#: The per-item reading of each benchmark's metric (shown with the ground truth).
METRIC = {"scanqa": "exact match with any reference (EM@1; EM-R after answer normalisation)",
          "sqa3d": "exact match with the annotated answer (EM@1; EM-R after answer normalisation)",
          "real3dqa": "exact match with any reference (EM; EM-R after answer normalisation)",
          "msqa": "GPT-score by a judge model (EM and EM-R against the first reference shown here)",
          "relspatialqa": "EM-R per question; a group counts when all its questions are right",
          "absspatialqa": "the option letter",
          "pope": "yes/no",
          "scan2cap": "corpus-level caption metrics (CIDEr, BLEU-4, METEOR, ROUGE-L at proposal IoU 0.5)",
          "scanrefer": "box IoU of the grounded points with the target object (Acc@0.25, Acc@0.5)",
          "multi3drefer": "F1 of the grounded objects' boxes against the targets (F1@0.25, F1@0.5)"}


def _qa_text(em: int, emr: int) -> tuple[bool, str]:
    if em:
        return True, "Correct: exact match with a reference answer."
    if emr:
        return True, "Correct after answer normalisation (EM-R); not an exact match (EM)."
    return False, "Wrong: no reference answer matches (EM and EM-R)."


def item_verdict(bench: str, row: dict[str, Any], pred: dict[str, Any] | None, scenes: Any = None) -> dict[str, Any]:
    """One item graded on its own with the benchmark's metric: ``{"family", "outcome", "correct", "verdict_text",
    ...metric fields}``. ``pred`` is a prediction row (:func:`pcharness.eval.bench.answer.extract_prediction`) or
    None (no answer). ``scenes`` (``get(scan) -> (xyz, instance)``) is needed for the referring benchmarks."""
    from pcharness.eval.bench.metrics import boxes, text
    from pcharness.eval.bench.metrics.benches import pred_answer, pred_groups

    out: dict[str, Any] = {"family": bench, "outcome": "answer" if pred is not None else "no_answer"}
    if pred is not None and pred.get("abstained"):
        out["abstain"] = True
    if pred is None:
        return {**out, "correct": False, "verdict_text": "Wrong: no answer was given."}
    t = pred_answer(pred)
    out["answer_text"] = t
    if bench in ("scanqa", "real3dqa", "sqa3d", "msqa"):
        refs = row["answers"][:1] if bench in ("sqa3d", "msqa") else row["answers"]
        em, emr = text.em_pair(t, refs)
        ok, words = _qa_text(em, emr)
        if bench == "msqa":
            words += " The reported MSQA metric is the judge's GPT-score."
        return {**out, "correct": ok, "em": em, "em_r": emr, "verdict_text": words}
    if bench == "relspatialqa":
        em, emr = text.em_pair(t, row["answers"], clean=text.clean_answer_scanreqa)
        ok, words = _qa_text(em, emr)
        return {**out, "correct": ok, "em": em, "em_r": emr, "verdict_text": words}
    if bench == "absspatialqa":
        letter = str(row.get("answer_letter") or row["answers"][0])
        ok = bool(text.abs_choice_correct(t, letter))
        return {**out, "correct": ok, "verdict_text": f"{'Correct' if ok else 'Wrong'}: the answer is {letter}."}
    if bench == "pope":
        said = text.pope_parse(t)
        want = "no" if str(row.get("label") or row["answers"][0]).strip().lower() == "no" else "yes"
        ok = said == want
        words = f"{'Correct' if ok else 'Wrong'}: said {said}, the label is {want}."
        if row.get("label_suspect"):
            words += " (This item's label is marked suspect.)"
        return {**out, "correct": ok, "verdict_text": words}
    if bench == "scan2cap":
        iou = float(row.get("iou") or 0.0)
        words = ("Not graded per item: captions are scored with corpus-level metrics (CIDEr, BLEU-4, METEOR, "
                 "ROUGE-L). ")
        words += (f"The given proposal overlaps the object (IoU {iou:.2f}), so the caption counts." if iou >= 0.5 else
                  f"The given proposal misses the object (IoU {iou:.2f} < 0.5), so the caption scores as empty.")
        return {**out, "correct": None, "proposal_iou": iou, "verdict_text": words}
    if bench in ("scanrefer", "multi3drefer"):
        if scenes is None:
            return {**out, "correct": None, "verdict_text": "Not graded: the ScanNet scan is not available here."}
        xyz, inst = scenes.get(str(row["scene"]))
        gboxes = [b for b in (boxes.object_box(xyz, inst, int(o)) for o in row.get("object_ids") or [])
                  if b is not None]
        if bench == "scanrefer":
            pbox, _ = boxes.points_box(xyz, list(pred.get("point_indices") or []))
            iou = boxes.aabb_iou(pbox, gboxes[0] if gboxes else None, float32=False)
            a25, a50 = boxes.acc_at(iou)
            if pbox is None:
                words = "Wrong: nothing was grounded."
            elif a50:
                words = f"Correct: box IoU {iou:.2f} (counts at 0.25 and 0.5)."
            elif a25:
                words = f"Partly correct: box IoU {iou:.2f} (counts at 0.25, not at 0.5)."
            else:
                words = f"Wrong: box IoU {iou:.2f} (needs 0.25)."
            return {**out, "correct": bool(a50), "box_iou": iou, "acc_0.25": a25, "acc_0.5": a50,
                    "verdict_text": words}
        pboxes = [b for b in (boxes.points_box(xyz, g)[0] for g in pred_groups(pred)) if b is not None]
        f25, f50 = boxes.f1_at(pboxes, gboxes)
        words = (f"F1 {f25:.2f} at IoU 0.25, {f50:.2f} at IoU 0.5 ({len(pboxes)} grounded object(s), "
                 f"{len(gboxes)} target(s)).")
        return {**out, "correct": f50 >= 1.0, "f1_0.25": f25, "f1_0.5": f50, "verdict_text": words}
    raise ValueError(f"unknown benchmark {bench!r}")


def run_outcome(run_dir: str | Path) -> str | None:
    """The run's outcome from ``run.json`` (None when unreadable)."""
    try:
        man = json.loads((Path(run_dir) / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return (man.get("outcome") or {}).get("outcome")


def verdict(task_file: str, task_id: str, private_dir: str | None, run_dir: str, profile: str | None = None
            ) -> dict[str, Any]:
    """The per-item verdict of the finished run ``run_dir`` (module docstring)."""
    from pcharness.eval.bench.answer import extract_prediction

    t = find_task(task_file, task_id)
    bench, item = str(t["bench"]), str(t["item_id"])
    oc = run_outcome(run_dir)
    if oc in INFRA_OUTCOMES:
        return {"task_id": task_id, "family": bench, "outcome": oc, "infra_failed": True, "correct": None}
    row = gt_row(bench, item, private_dir, profile)
    pred = extract_prediction(run_dir, item, t.get("answer_kind") or "open_qa")
    scenes = None
    if bench in ("scanrefer", "multi3drefer"):
        from pcharness.eval.bench.grade import ScanNetScenes

        scenes = ScanNetScenes(profile, keep=1)
        try:
            scenes.get(str(row["scene"]))
        except Exception:  # noqa: BLE001  (graded as unavailable)
            scenes = None
    return {"task_id": task_id, **item_verdict(bench, row, pred, scenes)}


def main(argv: list[str] | None = None) -> int:
    """CLI (module docstring). Prints one JSON object."""
    ap = argparse.ArgumentParser(prog="python -m pcharness.eval.bench.gui_truth")
    ap.add_argument("what", choices=("truth", "verdict"))
    ap.add_argument("--task-file", required=True)
    ap.add_argument("--task-id", required=True)
    ap.add_argument("--private", default=None)
    ap.add_argument("--run", default=None)
    ap.add_argument("--profile", default=None)
    a = ap.parse_args(argv)
    try:
        if a.what == "truth":
            out = truth(a.task_file, a.task_id, a.private, a.profile)
        else:
            if not a.run:
                raise ValueError("verdict needs --run RUN_DIR")
            out = verdict(a.task_file, a.task_id, a.private, a.run, a.profile)
    except Exception as e:  # noqa: BLE001  (reported to the GUI as data)
        print(json.dumps({"error": f"{type(e).__name__}: {e}"}))
        return 1
    print(json.dumps(out, separators=(",", ":")))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
