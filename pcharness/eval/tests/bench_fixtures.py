"""Tiny hand-made copies of every original benchmark file format, for the ``pcharness.eval.bench`` tests.

:func:`write_fixture` writes, under one directory, a two-scan ScanNet ``scans/`` tree (binary PLY, ``.txt`` with
``axisAlignment``, aggregation, segs) and one small file per benchmark download, laid out like the releases, plus
``data.local.yaml`` naming them as the ``fixture`` profile. :func:`use_fixture` points ``pcharness.data.roots`` at it
(``$PCH_DATA_LOCAL``) and clears the loaders' caches. No real data: every value is made up.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np

SCANS = ("scene0011_00", "scene0050_00")
#: axisAlignment of the fixture scans: +90 degrees about z, then a translation.
AXIS = [[0.0, -1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 2.0], [0.0, 0.0, 1.0, -0.5], [0.0, 0.0, 0.0, 1.0]]


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    """A binary little-endian PLY with float x/y/z and uchar red/green/blue vertices and an empty face list."""
    path.parent.mkdir(parents=True, exist_ok=True)
    head = ("ply\nformat binary_little_endian 1.0\ncomment fixture\n"
            f"element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\n"
            "element face 0\nproperty list uchar int vertex_indices\nend_header\n").encode()
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1"),
                   ("alpha", "u1")])
    v = np.zeros(len(xyz), dtype=dt)
    v["x"], v["y"], v["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    v["red"], v["green"], v["blue"], v["alpha"] = rgb[:, 0], rgb[:, 1], rgb[:, 2], 255
    path.write_bytes(head + v.tobytes())


def write_torch_like(path: Path, obj) -> None:
    """A zip archive shaped like ``torch.save`` output (``<stem>/data.pkl``) holding a plain pickle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"{path.stem}/data.pkl", pickle.dumps(obj, protocol=2))
        z.writestr(f"{path.stem}/version", "3\n")


def _scan(root: Path, scan: str, n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    xyz = rng.uniform(-1.5, 2.5, (n, 3)).astype(np.float32)
    rgb = rng.integers(0, 256, (n, 3)).astype(np.uint8)
    d = root / "scans" / scan
    write_ply(d / f"{scan}_vh_clean_2.ply", xyz, rgb)
    (d / f"{scan}.txt").write_text("sceneType = Office\naxisAlignment = "
                                   + " ".join(str(v) for row in AXIS for v in row) + "\n", encoding="utf-8")
    seg = [i // 2 for i in range(n)]                     # segment k = vertices 2k, 2k+1
    (d / f"{scan}_vh_clean_2.0.010000.segs.json").write_text(json.dumps({"segIndices": seg}), encoding="utf-8")
    groups = [{"id": 0, "objectId": 0, "segments": [0, 1], "label": "chair"},
              {"id": 1, "objectId": 1, "segments": [2], "label": "table"},
              {"id": 2, "objectId": 2, "segments": [3, 4], "label": "trash can"}]
    (d / f"{scan}.aggregation.json").write_text(json.dumps({"sceneId": scan, "segGroups": groups}), encoding="utf-8")
    return {"xyz": xyz, "rgb": rgb}


def write_fixture(root: Path) -> dict:
    """Write the fixture tree under ``root`` and return ``{"local": data.local.yaml, "scenes": {...}}``."""
    root = Path(root)
    scenes = {SCANS[0]: _scan(root, SCANS[0], 400, 0), SCANS[1]: _scan(root, SCANS[1], 300, 1)}
    j = lambda p, obj: (p.parent.mkdir(parents=True, exist_ok=True),  # noqa: E731
                        p.write_text(json.dumps(obj), encoding="utf-8"))
    # ScanQA
    j(root / "ScanQA" / "ScanQA_v1.0_val.json", [
        {"answers": ["brown", "dark brown"], "object_ids": [0], "object_names": ["chair"],
         "question": "What color is the chair?", "question_id": "val-scene0011-0", "scene_id": SCANS[0]},
        {"answers": ["2"], "object_ids": [0, 1], "object_names": ["chair", "table"],
         "question": "How many chairs are there?", "question_id": "val-scene0050-3", "scene_id": SCANS[1]}])
    # SQA3D
    pos = {"x": 0.25, "y": -0.5, "z": 0}
    rot = {"_x": 0, "_y": 0, "_z": 0.0, "_w": 1.0}
    j(root / "SQA3D" / "v1_balanced_questions_test_scannetv2.json", {"info": {}, "questions": [
        {"scene_id": SCANS[0], "situation": "I am sitting on the chair.", "alternative_situation": [],
         "question": "What is in front of me?", "question_id": 220602000002}]})
    j(root / "SQA3D" / "v1_balanced_sqa_annotations_test_scannetv2.json", {"info": {}, "annotations": [
        {"scene_id": SCANS[0], "question_type": "N/A", "answer_type": "other", "question_id": 220602000002,
         "answers": [{"answer": "table", "answer_confidence": "yes", "answer_id": 1}], "rotation": rot,
         "position": pos}]})
    # Real-3DQA
    p = root / "Real-3DQA" / "data" / "test" / "debiased_test.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"question_id": "220602000029", "scene_id": SCANS[1], "question_type": "navigation",
                             "situation": "I am facing the door.", "alternative_situation": [],
                             "question": "Can I walk forward?", "answer": "no",
                             "position": {"x": -0.5, "y": 0.5, "z": 0},
                             "rotation": {"_x": 0, "_y": 0, "_z": 0.7071067811865476, "_w": 0.7071067811865476}})
                 + "\n", encoding="utf-8")
    # ScanReQA (+ a fix file made for this upstream file)
    rel = [{"answers": ["the chair"], "question": "What is next to the table the table?", "question_id": "val-scene0011-2-0",
            "scene_id": SCANS[0], "object_ids": [0, 1]},
           {"answers": ["the table"], "question": "What is next to the chair?", "question_id": "val-scene0011-2-1",
            "scene_id": SCANS[0], "object_ids": [0, 1]},
           {"answers": ["x"], "question": "What is is a thing the thing?", "question_id": "val-scene0050-4-0",
            "scene_id": SCANS[1], "object_ids": [2]},
           {"answers": ["y"], "question": "What is is a thing too the thing?", "question_id": "val-scene0050-4-1",
            "scene_id": SCANS[1], "object_ids": [2]}]
    j(root / "ScanReQA" / "Rel_SpatialQA.json", rel)
    j(root / "ScanReQA" / "Abs_SpatialQA.json", [
        {"answers": ["C"], "question": "Where is the chair?\nA. (0.00, 0.00, 0.00)\nB. (1.00, 1.00, 0.50)\n"
                                         "C. (2.00, 0.50, 0.40)\nD. (0.50, 2.00, 1.00)\n",
         "question_id": "val-scene0011-2", "scene_id": SCANS[0], "object_ids": [0]}])
    sha = hashlib.sha256((root / "ScanReQA" / "Rel_SpatialQA.json").read_bytes()).hexdigest()
    j(root / "relspatialqa_fix.json", {
        "_doc": "fixture", "upstream_file": "Rel_SpatialQA.json", "upstream_sha256": sha,
        "replace": {"val-scene0011-2-0": {"original": {"question": rel[0]["question"], "answers": rel[0]["answers"]},
                                          "question": "What is next to the table?", "reason": "doubled"}},
        "drop": {r["question_id"]: {"original": {"question": r["question"], "answers": r["answers"]},
                                    "reason": "not spatial"} for r in rel[2:]}})
    # 3D-POPE (zip of the three template_1 files)
    pope = {}
    for kind, items in (("random", [("toilets", "no"), ("chairs", "yes")]),
                        ("popular", [("trash cans", "no"), ("tables", "yes")]),
                        ("adversarial", [("mice", "no"), ("lamps", "no")])):
        pope[kind] = [{"id": f"{SCANS[i % 2]}${kind}_template_1${i}", "scene_id": SCANS[i % 2],
                       "conversations": [{"from": "human", "value": f"Are there any {noun} in the room?\n<image>"}],
                       "ground_truth_answer": ans, "question_type": kind, "template": "template_1"}
                      for i, (noun, ans) in enumerate(items)]
    (root / "3D-POPE").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(root / "3D-POPE" / "scannet_scannet200.zip", "w") as z:
        for kind, rows in pope.items():
            z.writestr(f"{kind}_template_1.json", json.dumps(rows))
            z.writestr(f"{kind}_template_2.json", "[]")
    # MSQA
    j(root / "MSQA" / "situated_qa_test_pure_txt.json", [
        {"question": f"What is at my {h} o'clock?", "answers": [f"answer {h}"], "type": "spatial relationship",
         "situation": f"I stand still {h}.", "position": [0.1 * h, -0.2, 0], "rotation": [0.0, 0.0, 0.0, 1.0],
         "index": 100 + h, "scene_id": SCANS[h % 2], "obj_ids": [1], "labels": ["table"]} for h in range(1, 6)])
    # ScanRefer
    j(root / "ScanRefer" / "ScanRefer_filtered_val.json", [
        {"scene_id": SCANS[0], "object_id": "1", "object_name": "table", "ann_id": "0",
         "description": "the table in the middle.", "token": ["the", "table"]},
        {"scene_id": SCANS[1], "object_id": "2", "object_name": "trash_can", "ann_id": "3",
         "description": "a trash can by the door.", "token": ["a"]}])
    # Multi3DRefer
    j(root / "Multi3DRefer" / "multi3drefer_val.json", [
        {"scene_id": SCANS[0], "object_name": "chair", "ann_id": 0, "description": "the chairs.", "object_ids": [0, 2],
         "eval_type": "mt", "spatial": False, "color": False, "texture": False, "shape": False},
        {"scene_id": SCANS[1], "object_name": "bed", "ann_id": 5, "description": "the bed.", "object_ids": [],
         "eval_type": "zt_wo_d", "spatial": False, "color": False, "texture": False, "shape": False}])
    # Scan2Cap (3D-LLaVA evaluation data)
    dc = root / "3D-LLaVA" / "densecap_scanrefer"
    j(dc / "scan2cap_mask3d_val.json", [
        {"scene_id": SCANS[0], "obj_id": 1, "pred_id": 1, "prompt": "Describe <OBJ001>.",
         "ref_captions": ["a small table.", "the table near the chair."], "iou": 0.8},
        {"scene_id": SCANS[0], "obj_id": 2, "pred_id": 0, "prompt": "Describe <OBJ000>.",
         "ref_captions": ["a trash can."], "iou": 0.3}])
    j(dc / "scan2cap_val_corpus.json", {f"{SCANS[0]}|1": ["sos a small table. eos"],
                                        f"{SCANS[0]}|2": ["sos a trash can. eos"]})
    write_torch_like(dc / "mask3d_inst_seg" / f"{SCANS[0]}.pt",
                     [{"label": "trash can", "segments": [6, 7, 8]}, {"label": "table", "segments": [4, 5]}])
    write_torch_like(dc / "mask3d_inst_seg" / f"{SCANS[1]}.pt", [{"label": "chair", "segments": [0, 1]}])
    local = root / "data.local.yaml"
    keys = {"scannet_scans": "scans", "scanqa": "ScanQA", "sqa3d_original": "SQA3D", "real3dqa": "Real-3DQA",
            "scanreqa": "ScanReQA", "pope3d": "3D-POPE/scannet_scannet200.zip", "msqa": "MSQA",
            "scanrefer": "ScanRefer", "multi3drefer": "Multi3DRefer", "scan2cap_mask3d": "3D-LLaVA/densecap_scanrefer"}
    local.write_text("profile: fixture\nfixture:\n" + "".join(f"  {k}: {(root / v).as_posix()}\n"
                                                              for k, v in keys.items()), encoding="utf-8")
    return {"local": local, "scenes": scenes, "fix": root / "relspatialqa_fix.json"}


def use_fixture(root: Path, monkeypatch) -> dict:
    """Write the fixture under ``root`` and make it the active data profile (plus its RelSpatialQA fix file)."""
    from pcharness.eval.bench import fixes, loaders

    info = write_fixture(root)
    monkeypatch.setenv("PCH_DATA_LOCAL", str(info["local"]))
    monkeypatch.delenv("PCH_DATA_PROFILE", raising=False)
    monkeypatch.setattr(fixes, "RELSPATIALQA_FIX", info["fix"])
    loaders._cached.cache_clear()
    return info
