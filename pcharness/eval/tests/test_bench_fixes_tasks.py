"""Shipped fixes (RelSpatialQA, 3D-POPE label check), task rendering, the payload check and the samplers."""

from __future__ import annotations

import hashlib
import json

import pytest
from bench_fixtures import SCANS

from pcharness.eval.bench import fixes, loaders as L, sample as S, tasks as T


# ---------------------------------------------------------------- fixes
def test_shipped_fix_files():
    fx = json.loads(fixes.RELSPATIALQA_FIX.read_text())
    assert set(fx) == {"_doc", "upstream_file", "upstream_sha256", "replace", "drop"}
    assert len(fx["replace"]) == 11 and len(fx["drop"]) == 2
    assert all(set(e) >= {"original", "reason"} and ({"question", "answers"} & set(e)) for e in fx["replace"].values())
    assert {k[:-2] for k in fx["drop"]} == {"val-scene0427-4"}   # one whole group
    pope = json.loads(fixes.POPE_SUSPECT_FILE.read_text())
    assert pope["count"] == len(pope["ids"]) == len(set(pope["ids"])) == 406
    assert sum(pope["by_type"].values()) == 406 and pope["_doc"] == fixes.POPE_RULE
    assert len(fixes.scannet200_classes()) == 200


def test_plural_rule():
    assert fixes.plural_forms("trash can") == ["trash cans"]
    assert fixes.plural_forms("shelf") == ["shelves", "shelfs"]
    assert fixes.plural_forms("knife") == ["knives"]
    assert fixes.plural_forms("box") == ["boxes", "box"]
    assert fixes.plural_forms("clothes") == ["clotheses", "clothes"]
    assert fixes.plural_forms("laundry") == ["laundries"]
    assert fixes.plural_forms("tray") == ["trays"]
    assert "mice" in fixes.plural_forms("mouse") and "people" in fixes.plural_forms("person")
    assert fixes.pope_category("Are there any trash cans in the room?") == "trash can"
    assert fixes.pope_category("Are there any clothes in the room?") == "clothes"
    assert fixes.pope_category("Are there any mice in the room?") == "mouse"
    assert fixes.pope_category("Are there any unicorns in the room?") is None
    assert fixes.pope_category("Is there a chair?") is None


def test_pope_suspects_rule(bench_data):
    rows = L.pope(suspects=[])
    # scene0011_00 carries chair/table/trash can: only the "no" item about trash cans in that scan is suspect
    assert fixes.pope_suspects(rows) == [f"{SCANS[0]}$popular_template_1$0"]
    doc = fixes.pope_suspect_doc(fixes.pope_suspects(rows), rows)
    assert doc["count"] == 1 and doc["by_type"] == {"popular": 1}
    assert [r["label_suspect"] for r in L.pope(suspects=fixes.pope_suspects(rows))].count(True) == 1


# ---------------------------------------------------------------- tasks
#: The task templates are frozen: the published episodes used exactly these texts.
TEMPLATE_PINS = {"open_qa": "c0d0f8eeed85e32be5ef748e74b73a9660b506ca39308e46f01e608c3d826e18",
                 "situated_qa": "52197b1f7ffaa220b85e6df3f020d834e6768969be054cea0af6caed71b09ede",
                 "yesno": "09f8907b2a2a2b1df09f188ab3e532af4ef2bb32b712c2c5df6302f1fe3195b5",
                 "mc_coord": "fc85d6ce6eec47e89b0affdef224af40cb9573a6d7196d144c3d35f91f390f13",
                 "caption": "a9a56bdc326abb472003dee626c36834782ff13539c32524e53f50e78dc9b9bf",
                 "refer": "8f59ed49dfeaf99cd58bf0272b3341d6b861e7681c164f46e8d02e78d165c383"}


def test_templates_pinned():
    assert T.TEMPLATE_SHA256 == TEMPLATE_PINS
    assert len(T.ICL_EXAMPLES) == 5
    assert hashlib.sha256(T._icl_block().encode()).hexdigest() == "bbb0e9862717a26e983428932f5ce2318664fabf38ebba56d5a051217a733fbc"


def test_tasks_from_fixture(bench_data):
    tasks = T.build_tasks()
    assert len(tasks) == 24
    by = {(t.bench, t.item_id): t for t in tasks}
    for t in tasks:
        assert T.TASK_ID_RE.match(t.task_id) and t.scene_ref["adapter"] == "scannet_neutral"
        assert T.SCENE_ID_RE.match(t.scene_ref["scene_id"]) and t.scene_ref["load_opts"] == {}
        assert T.BenchTask.from_dict(t.to_dict()) == t
        assert set(t.agent_view()) == set(T.AGENT_KEYS)
    sq = by[("sqa3d", "220602000002")]
    assert sq.template_id == "situated_qa" and sq.ego_pose["yaw_deg"] == -90.0 and T.EGO_LINE in sq.prompt
    assert sq.prompt.endswith("Situation: I am sitting on the chair.\n" + T.EGO_LINE
                              + "\nQuestion: What is in front of me?\nAnswer:")
    cap = by[("scan2cap", f"{SCANS[0]}|1")]
    assert cap.given_object == {"proposal_id": 1} and cap.prompt.startswith(T.ICL_HEADER)
    mc = by[("absspatialqa", "val-scene0011-2")]
    assert mc.choices == ("A", "B", "C", "D") and mc.answer_kind == "mc" and "D. (0.50, 2.00, 1.00)\nAnswer" in mc.prompt
    assert by[("pope", f"{SCANS[0]}$random_template_1$0")].answer_kind == "yesno"
    assert by[("multi3drefer", f"{SCANS[1]}|5")].answer_kind == "refer"
    assert by[("scanqa", "val-scene0011-0")].question == "What color is the chair?"
    counts, bad = T.check_all()
    assert bad == [] and sum(counts.values()) == 24


def test_payload_check_catches_leaks(bench_data):
    row = dict(L.gt_rows("scanqa")[0])
    t = T.task_from_row(row)
    assert T.payload_problems(t, row) == []
    leak = T.BenchTask(t.task_id, {"adapter": "scannet", "scene_id": SCANS[0], "load_opts": {}}, t.prompt,
                       t.answer_kind, t.template_id, t.bench, t.item_id)
    probs = " ".join(T.payload_problems(leak, row))
    assert "scene_ref not neutral" in probs and "ScanNet scan name" in probs
    bad = T.BenchTask(t.task_id, t.scene_ref, t.prompt + "\nhint: brown (scanqa)", t.answer_kind, t.template_id,
                      t.bench, t.item_id)
    probs = " ".join(T.payload_problems(bad, row))
    assert "template rendering" in probs and "'scanqa'" in probs and "reference answer 'brown'" in probs


def test_ego_pose_from():
    assert T.ego_pose_from({"position": [1, 2, 3], "rotation": [0, 0, 0, 1]}) == {"position": [1.0, 2.0, 3.0],
                                                                                    "yaw_deg": 0.0}
    s = 2 ** -0.5
    assert T.ego_pose_from({"position": [0, 0, 0], "rotation": [0, 0, s, s]})["yaw_deg"] == 90.0
    with pytest.raises(ValueError):
        T.ego_pose_from({"position": [0, 0, 0], "rotation": [0, 0, 0, 0]})


# ---------------------------------------------------------------- samples and subsets
def test_sample_units_and_strata(bench_data):
    rel = S.sample_bench("relspatialqa", 1, seed=0)
    assert {r["unit"] for r in rel} == {"val-scene0011-2"} and len(rel) == 2   # the whole group
    pope = S.sample_bench("pope", 3, seed=0)
    assert sorted(r["stratum"] for r in pope) == ["adversarial", "popular", "random"]
    s2c = S.sample_bench("scan2cap", 5, seed=0)
    assert [r["id"] for r in s2c] == [f"{SCANS[0]}|1"]                         # iou 0.3 is filtered out
    assert len(S.sample_bench("scan2cap", 5, seed=0, scan2cap_min_iou=None)) == 2
    assert S.sample("all", 1, seed=3) == S.sample("all", 1, seed=3)
    assert S.sample_bench("scanqa", 0) == []


def test_ids_file(bench_data, run_dir):
    p = run_dir / "ids.jsonl"
    p.write_text(json.dumps({"bench": "scanqa", "id": "val-scene0050-3"}) + "\n"
                 + json.dumps({"bench": "pope", "id": f"{SCANS[0]}$random_template_1$0"}) + "\n")
    assert [r["id"] for r in S.read_ids_file(p, "scanqa")] == ["val-scene0050-3"]
    p.write_text(json.dumps({"bench": "scanqa", "id": "nope"}) + "\n")
    with pytest.raises(KeyError):
        S.read_ids_file(p)


def test_shipped_subset():
    assert "release_v1" in S.subset_names()
    rows = S.subset_rows("release_v1")
    doc = json.loads(S.subset_path("release_v1").read_text())
    assert len(rows) == doc["total"] == 993 and len({(r["bench"], r["id"]) for r in rows}) == 993
    assert {b: sum(r["bench"] == b for r in rows) for b in L.BENCHES} == doc["counts"]
    assert doc["counts"]["relspatialqa"] == 93 and set(doc["items"]) == set(L.BENCHES)
    assert [r["bench"] for r in S.subset_rows("release_v1", "pope")] == ["pope"] * 100
    with pytest.raises(KeyError):
        S.subset_path("nope")


def _real(*benches):
    try:
        return L.data_path(L.SCANS_KEY).is_dir() and all(L.available(b) for b in benches)
    except (KeyError, ValueError):
        return False


def test_real_subset_items_and_prompts():
    """Every subset id is an item of its benchmark, and the rendered prompts are byte-identical to the published
    episodes' (pinned digest)."""
    if not _real(*L.BENCHES):
        pytest.skip("benchmark downloads not configured")
    from pcharness.eval.bench.run import tasks_for

    rows = S.subset_rows("release_v1", check=True)
    tasks = tasks_for(rows)
    assert len(tasks) == 993
    digest = hashlib.sha256("\x1e".join(t.prompt for t in tasks).encode()).hexdigest()
    assert digest == "b86bc1302e13e503776e82c4e547b8cb112df243eb837a0c24df2df12c8a288f"


def test_real_sampler_reproduces_refer_lists():
    if not _real("scanrefer", "multi3drefer"):
        pytest.skip("ScanRefer / Multi3DRefer not configured")
    doc = json.loads(S.subset_path("release_v1").read_text())
    for b in ("scanrefer", "multi3drefer"):
        assert [r["id"] for r in S.sample_bench(b, 100, 0)] == doc["items"][b]
