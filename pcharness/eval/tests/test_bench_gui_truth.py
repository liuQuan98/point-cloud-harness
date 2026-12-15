"""The GUI bridge of the benchmark evaluator (``pcharness.eval.bench.gui_truth``) on the hand-made original-format
files: ground truth per benchmark (reference answers, the referred objects' points), per-item verdicts with each
benchmark's metric, the ground-truth folder vs the data configuration, and the CLI's JSON."""

from __future__ import annotations

import json

import numpy as np
import pytest

from pcharness.eval.bench import gui_truth as G
from pcharness.eval.bench import loaders as L


def _task_file(run_dir, bench: str, row: dict) -> tuple:
    from pcharness.eval.bench.tasks import task_from_row

    t = task_from_row(row)
    tf = run_dir / "tasks.jsonl"
    tf.write_text(json.dumps(t.to_dict()) + "\n", encoding="utf-8")
    return tf, t


def test_truth_of_qa_and_referring_items(bench_data, run_dir):
    row = L.gt_rows("scanqa")[0]
    tf, t = _task_file(run_dir, "scanqa", row)
    out = G.truth(str(tf), t.task_id, None)
    assert out["family"] == "scanqa" and out["answer"] == row["answers"] and out["roles"] == {}
    ref = L.gt_rows("scanrefer")[0]
    tf, t = _task_file(run_dir, "scanrefer", ref)
    out = G.truth(str(tf), t.task_id, None)
    from pcharness.eval.bench.gt import load_scannet_vertex_gt

    want = load_scannet_vertex_gt(ref["scene"]).object_rows(int(ref["object_ids"][0])).tolist()
    assert out["answer"] is None and out["roles"] == {"target": [want]} and want
    with pytest.raises(KeyError):
        G.truth(str(tf), "bench-refer-000000000000", None)


def test_ground_truth_folder_wins_over_the_data_configuration(bench_data, run_dir):
    row = dict(L.gt_rows("scanqa")[0])
    L.write_jsonl(run_dir / "gt" / "scanqa.jsonl", [dict(row, answers=["replaced"])])
    assert G.gt_row("scanqa", row["id"], run_dir)["answers"] == ["replaced"]        # <dir>/gt/<bench>.jsonl
    assert G.gt_row("scanqa", row["id"], run_dir / "gt")["answers"] == ["replaced"]  # <dir>/<bench>.jsonl
    assert G.gt_row("scanqa", row["id"], run_dir / "nothing")["answers"] == row["answers"]


def test_item_verdicts_per_benchmark(bench_data):
    from pcharness.eval.bench.grade import ScanNetScenes

    qa = L.gt_rows("scanqa")[0]
    assert G.item_verdict("scanqa", qa, {"id": qa["id"], "answer": qa["answers"][0]})["correct"] is True
    v = G.item_verdict("scanqa", qa, {"id": qa["id"], "answer": "purple"})
    assert v["correct"] is False and v["verdict_text"].startswith("Wrong")
    assert G.item_verdict("scanqa", qa, None)["verdict_text"] == "Wrong: no answer was given."
    pope = L.gt_rows("pope")[0]
    lab = str(pope.get("label") or pope["answers"][0]).lower()
    assert G.item_verdict("pope", pope, {"id": pope["id"], "answer": lab.capitalize()})["correct"] is True
    absq = L.gt_rows("absspatialqa")[0]
    letter = str(absq.get("answer_letter") or absq["answers"][0])
    assert G.item_verdict("absspatialqa", absq, {"id": absq["id"], "answer": letter})["correct"] is True
    cap = L.gt_rows("scan2cap")[0]
    assert G.item_verdict("scan2cap", cap, {"id": cap["id"], "answer": "a chair"})["correct"] is None
    scenes = ScanNetScenes()
    ref = L.gt_rows("scanrefer")[0]
    xyz, inst = scenes.get(ref["scene"])
    ids = np.flatnonzero(inst == int(ref["object_ids"][0])).tolist()
    v = G.item_verdict("scanrefer", ref, {"id": ref["id"], "point_indices": ids}, scenes)
    assert v["correct"] is True and v["box_iou"] == pytest.approx(1.0) and v["verdict_text"].startswith("Correct")
    v = G.item_verdict("scanrefer", ref, {"id": ref["id"], "point_indices": []}, scenes)
    assert v["correct"] is False and v["verdict_text"] == "Wrong: nothing was grounded."
    assert G.item_verdict("scanrefer", ref, {"id": ref["id"], "point_indices": ids})["correct"] is None
    m3 = L.gt_rows("multi3drefer")[0]
    groups = [np.flatnonzero(inst_m == int(o)).tolist() for o in m3["object_ids"]
              for inst_m in [scenes.get(m3["scene"])[1]]]
    v = G.item_verdict("multi3drefer", m3, {"id": m3["id"], "point_groups": groups}, scenes)
    assert v["f1_0.5"] == pytest.approx(1.0) and v["correct"] is True


def test_cli_prints_one_json_object(bench_data, run_dir, capsys):
    row = L.gt_rows("scanqa")[0]
    tf, t = _task_file(run_dir, "scanqa", row)
    assert G.main(["truth", "--task-file", str(tf), "--task-id", t.task_id]) == 0
    assert json.loads(capsys.readouterr().out)["answer"] == row["answers"]
    assert G.main(["verdict", "--task-file", str(tf), "--task-id", t.task_id]) == 1
    assert "needs --run" in json.loads(capsys.readouterr().out)["error"]
