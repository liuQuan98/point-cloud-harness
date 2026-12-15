"""Benchmark loaders on hand-made copies of each original file format, plus real-data checks that skip without the
downloads."""

from __future__ import annotations

import json
import math
import zipfile

import numpy as np
import pytest
from bench_fixtures import AXIS, SCANS

from pcharness.eval.bench import fixes, loaders as L
from pcharness.eval.bench.scenes import instance_gt
from pcharness.eval.bench.tasks import ego_pose_from

BASE = {"bench", "id", "scene", "question", "answers"}
EXTRA = {"scanqa": {"object_ids", "object_names"}, "scan2cap": {"object_id", "pred_id", "iou", "ref_captions"},
         "sqa3d": {"situation", "pose", "answer_type"}, "msqa": {"situation", "pose", "judge_question", "type"},
         "real3dqa": {"situation", "pose", "question_type"}, "relspatialqa": {"group"},
         "absspatialqa": {"choices", "answer_letter"}, "pope": {"label", "type", "label_suspect"},
         "scanrefer": {"object_ids", "object_name"}, "multi3drefer": {"object_ids", "object_name", "eval_type"}}


def test_schema_and_counts(bench_data):
    want = {"scanqa": 2, "scan2cap": 2, "sqa3d": 1, "msqa": 5, "real3dqa": 1, "relspatialqa": 2, "absspatialqa": 1,
            "pope": 6, "scanrefer": 2, "multi3drefer": 2}
    for b in L.BENCHES:
        rows = L.load(b)
        assert len(rows) == want[b], b
        for r in rows:
            keys = set(r) - {"fix"}
            assert keys == BASE | EXTRA[b], (b, sorted(keys))
            assert r["bench"] == b and isinstance(r["id"], str) and r["scene"] in SCANS
            assert all(isinstance(a, str) for a in r["answers"])
        json.dumps(rows)  # JSON-serialisable


def test_ids_and_fields(bench_data):
    assert [r["id"] for r in L.load("scanqa")] == ["val-scene0011-0", "val-scene0050-3"]
    assert L.load("sqa3d")[0]["id"] == "220602000002" and L.load("sqa3d")[0]["answers"] == ["table"]
    s2c = L.load("scan2cap")
    assert s2c[0]["id"] == f"{SCANS[0]}|1" and s2c[0]["pred_id"] == 1 and s2c[0]["question"] == "Describe this object."
    assert s2c[0]["answers"] == s2c[0]["ref_captions"] == ["a small table.", "the table near the chair."]
    sr = L.load("scanrefer")
    assert sr[1]["id"] == f"{SCANS[1]}|2|3" and sr[1]["object_ids"] == [2] and sr[1]["answers"] == []
    m3 = L.load("multi3drefer")
    assert m3[0]["id"] == f"{SCANS[0]}|0" and m3[0]["object_ids"] == [0, 2] and m3[1]["object_ids"] == []
    ab = L.load("absspatialqa")[0]
    assert ab["choices"] == ["A", "B", "C", "D"] and ab["answer_letter"] == "C" and ab["answers"] == ["C"]
    po = L.load("pope")
    assert po[0]["question"] == "Are there any toilets in the room?" and po[0]["label"] == "no"
    assert [r["type"] for r in po] == ["random"] * 2 + ["popular"] * 2 + ["adversarial"] * 2
    shipped = set(fixes.pope_suspect_ids())
    assert [r["label_suspect"] for r in po] == [r["id"] in shipped for r in po]  # the shipped list decides
    assert not any(r["label_suspect"] for r in L.pope(suspects=[]))
    assert L.scan2cap_corpus() == {f"{SCANS[0]}|1": ["sos a small table. eos"], f"{SCANS[0]}|2": ["sos a trash can. eos"]}


def test_pope_folder_or_zip(bench_data, run_dir):
    d = run_dir / "pope_dir"
    d.mkdir()
    with zipfile.ZipFile(run_dir / "3D-POPE" / "scannet_scannet200.zip") as z:
        z.extractall(d)
    assert L.pope(d) == L.pope(run_dir / "3D-POPE") == L.pope()


def test_sqa3d_pose_conversion(bench_data):
    """position = A (p + c) + t with c the raw vertices' box centre; rotation = R(A) q Rz(180)."""
    xyz = bench_data["scenes"][SCANS[0]]["xyz"]
    c = ((xyz.max(0) + xyz.min(0)) / np.float32(2)).astype(np.float64)
    a = np.asarray(AXIS)
    want = a[:3, :3] @ (np.array([0.25, -0.5, 0.0]) + c) + a[:3, 3]
    r = L.load("sqa3d")[0]
    assert np.allclose(r["pose"]["position"], want, atol=1e-9)
    assert ego_pose_from(r["pose"])["yaw_deg"] == -90.0  # identity quaternion faces -x; then +90 deg about z
    re = L.load("real3dqa")[0]
    assert ego_pose_from(re["pose"])["yaw_deg"] == 0.0  # +90 (q) +90 (A) +180 (facing) = 0


def test_msqa_order_ids_pose(bench_data):
    rows = L.load("msqa")
    import random

    order = list(range(1, 6))
    random.Random(L.MSQA_SEED).shuffle(order)
    assert [r["id"] for r in rows] == [f"msqa_{100 + h}" for h in order]
    r = rows[0]
    assert r["judge_question"] == f"{r['situation']} {r['question']}"
    assert r["pose"]["position"] == pytest.approx([0.1 * order[0], -0.2, 0.0])
    assert abs(ego_pose_from(r["pose"])["yaw_deg"]) == 180.0


def test_relspatialqa_fix(bench_data, run_dir):
    rows = L.load("relspatialqa")
    assert [r["id"] for r in rows] == ["val-scene0011-2-0", "val-scene0011-2-1"]
    assert rows[0]["question"] == "What is next to the table?" and rows[0]["fix"]["file"] == "relspatialqa_fix.json"
    assert "fix" not in rows[1] and rows[0]["group"] == rows[1]["group"] == "val-scene0011-2"
    up = run_dir / "ScanReQA" / "Rel_SpatialQA.json"
    data = json.loads(up.read_text())
    data[0]["answers"] = ["changed"]
    up.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="sha256"):
        L.relspatialqa()
    with pytest.raises(ValueError, match="recorded upstream"):
        L.relspatialqa(check_sha256=False)


def test_write_gt_cli(bench_data, run_dir, capsys):
    out = run_dir / "gt"
    assert L.main(["--write-gt", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == sorted([f"{b}.jsonl" for b in L.BENCHES] + ["scan2cap_corpus.jsonl"])
    assert L.read_gt(out, "pope") == L.load("pope")
    assert "total" in capsys.readouterr().out


def test_instance_gt(bench_data, run_dir):
    inst = instance_gt(SCANS[0])
    # segments: k = vertices 2k, 2k+1; objects 0: segs 0,1; 1: seg 2; 2: segs 3,4
    assert inst[:12].tolist() == [0, 0, 0, 0, 1, 1, 2, 2, 2, 2, -1, -1] and (inst[12:] == -1).all()
    assert len(inst) == len(bench_data["scenes"][SCANS[0]]["xyz"])


def test_parse_benches():
    assert L.parse_benches("pope,scanqa") == ["scanqa", "pope"]
    with pytest.raises(ValueError):
        L.parse_benches("nope")


# ---------------------------------------------------------------- real downloads (skip when absent)
COUNTS = {"scanqa": 4675, "scan2cap": 2007, "sqa3d": 3519, "msqa": 826, "real3dqa": 1485, "relspatialqa": 5521,
          "absspatialqa": 2673, "pope": 5142, "scanrefer": 9508, "multi3drefer": 11120}


def _have(*benches: str) -> bool:
    """Whether the downloads of ``benches`` and the ScanNet scans are configured and present."""
    try:
        scans = L.data_path(L.SCANS_KEY).is_dir()
    except (KeyError, ValueError):
        return False
    return scans and all(L.available(b) for b in benches)


@pytest.mark.parametrize("bench", L.BENCHES)
def test_real_counts(bench):
    if not L.available(bench) or (bench in L.SITUATED and not _have(bench)):
        pytest.skip(f"{bench} download not configured")
    rows = L.gt_rows(bench)
    assert len(rows) == COUNTS[bench]
    assert len({r["id"] for r in rows}) == len(rows)
    if bench in L.SITUATED:
        assert all(math.isfinite(v) for r in rows for v in r["pose"]["position"] + r["pose"]["rotation"])
    if bench == "pope":
        assert sum(r["label_suspect"] for r in rows) == 406
    if bench == "relspatialqa":
        assert sum("fix" in r for r in rows) == 11


def test_real_pope_suspects_recomputed():
    """The shipped label_suspect list equals the rule recomputed from the ScanNet aggregation files."""
    if not _have("pope"):
        pytest.skip("3D-POPE or ScanNet not configured")
    rows = L.pope(suspects=[])
    assert fixes.pope_suspects(rows) == fixes.pope_suspect_ids()
