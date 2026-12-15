"""The benchmark grader end to end on tiny synthetic GT (all ten benchmarks), the MSQA judge client with a fake
transport, and the prediction export with per-object point groups. No network, no real data."""

import json

import numpy as np
import pytest

from pcharness.eval.bench import grade as G
from pcharness.eval.bench import judge as J
from pcharness.eval.bench import preds as P
from pcharness.eval.bench.metrics import coco


def _w(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _scene(d, scan):
    """Two unit cubes of points: object 1 at the origin, object 2 at x = 2..3; a few background points."""
    g = np.stack(np.meshgrid(*[np.linspace(0, 1, 3)] * 3), -1).reshape(-1, 3)
    xyz = np.concatenate([g, g + [2, 0, 0], [[5, 5, 5], [6, 6, 6]]])
    inst = np.concatenate([np.full(27, 1), np.full(27, 2), [-1, -1]])
    np.savez(d / f"{scan}.npz", xyz=xyz, instance=inst)
    return xyz


def _fixture(root):
    gt, pr, sc = root / "gt", root / "preds", root / "scenes"
    sc.mkdir(parents=True)
    for s in ("scene0001_00", "scene0002_00"):
        _scene(sc, s)
    S = ["scene0001_00", "scene0002_00", "scene0002_00", "scene0001_00"]
    _w(gt / "scanqa.jsonl", [{"bench": "scanqa", "id": f"q{i}", "scene": S[i], "question": "?",
                              "answers": [a, "x"]} for i, a in enumerate(["brown", "two", "sofa", "left"])])
    _w(pr / "scanqa.jsonl", [{"id": "q0", "answer": "Brown."}, {"id": "q1", "answer": "2"},
                             {"id": "q2", "prediction": {"answer": "A couch"}}, {"id": "q3", "answer": "on the left"}])
    for b in ("sqa3d", "real3dqa"):
        _w(gt / f"{b}.jsonl", [{"bench": b, "id": f"s{i}", "scene": S[i], "question": "?", "answers": [a]}
                               for i, a in enumerate(["yes", "two", "left", "chair"])])
        _w(pr / f"{b}.jsonl", [{"id": "s0", "answer": "Yes"}, {"id": "s1", "answer": "3"},
                               {"id": "s2", "answer": "To your left"}, {"id": "s3", "answer": "chair"}])
    _w(gt / "msqa.jsonl", [{"bench": "msqa", "id": f"m{i}", "scene": S[i], "question": "q", "judge_question": f"jq{i}",
                            "answers": ["the lamp is on the desk."]} for i in range(4)])
    _w(pr / "msqa.jsonl", [{"id": f"m{i}", "answer": a} for i, a in
                           enumerate(["On the desk", "lamp is on the desk", "no idea", ""])])
    _w(gt / "relspatialqa.jsonl", [{"bench": "relspatialqa", "id": f"val-scene0001-{g}-{k}", "scene": S[g],
                                    "question": "?", "answers": ["the table"], "group": f"val-scene0001-{g}"}
                                   for g in range(2) for k in range(2)])
    _w(pr / "relspatialqa.jsonl", [{"id": "val-scene0001-0-0", "answer": "The table"},
                                   {"id": "val-scene0001-0-1", "answer": "a table"},
                                   {"id": "val-scene0001-1-0", "answer": "table"},
                                   {"id": "val-scene0001-1-1", "answer": "chair"}])
    _w(gt / "absspatialqa.jsonl", [{"bench": "absspatialqa", "id": f"a{i}", "scene": S[i], "question": "?",
                                    "answers": [L], "answer_letter": L, "choices": {}} for i, L in enumerate("ABCD")])
    _w(pr / "absspatialqa.jsonl", [{"id": "a0", "answer": "A"}, {"id": "a1", "answer": "b"},
                                   {"id": "a2", "answer": "C."}, {"id": "a3", "answer": "A"}])
    labels = ["yes", "yes", "no", "no"]
    _w(gt / "pope.jsonl", [{"bench": "pope", "id": f"p{i}", "scene": S[i], "question": "?", "answers": [L],
                            "label": L, "type": t, "label_suspect": i == 3}
                           for i, (L, t) in enumerate(zip(labels, ["random", "popular", "adversarial", "random"]))])
    _w(pr / "pope.jsonl", [{"id": "p0", "answer": "Yes"}, {"id": "p1", "answer": "No, there is not."},
                           {"id": "p2", "answer": "Yes, one."}, {"id": "p3", "answer": "Yes"}])
    _w(gt / "scan2cap.jsonl", [{"bench": "scan2cap", "id": f"{S[i]}|{i}", "scene": S[i], "question": "Describe.",
                                "answers": [], "object_id": i, "pred_id": i, "iou": iou,
                                "ref_captions": ["sos a black chair eos", "sos the chair is black eos"]}
                               for i, iou in enumerate([0.9, 0.3, 0.6, 0.7])])
    _w(pr / "scan2cap.jsonl", [{"id": f"{S[i]}|{i}", "answer": "This is a black chair"} for i in range(4)])
    _w(gt / "scanrefer.jsonl", [{"bench": "scanrefer", "id": f"{S[i]}|{o}|0", "scene": S[i], "question": "?",
                                 "answers": [], "object_ids": [o], "object_name": "box"}
                                for i, o in enumerate([1, 2, 1, 2])])
    _w(pr / "scanrefer.jsonl", [{"id": "scene0001_00|1|0", "point_indices": list(range(27))},
                                {"id": "scene0002_00|2|0", "point_indices": list(range(27))},
                                {"id": "scene0002_00|1|0", "point_indices": list(range(27))},
                                {"id": "scene0001_00|2|0", "point_indices": []}])
    _w(gt / "multi3drefer.jsonl", [
        {"bench": "multi3drefer", "id": "scene0001_00|0", "scene": S[0], "question": "?", "answers": [],
         "object_ids": [1, 2], "eval_type": "mt"},
        {"bench": "multi3drefer", "id": "scene0002_00|1", "scene": S[1], "question": "?", "answers": [],
         "object_ids": [], "eval_type": "zt_wo_d"},
        {"bench": "multi3drefer", "id": "scene0002_00|2", "scene": S[2], "question": "?", "answers": [],
         "object_ids": [2], "eval_type": "st_wo_d"},
        {"bench": "multi3drefer", "id": "scene0001_00|3", "scene": S[3], "question": "?", "answers": [],
         "object_ids": [1, 2], "eval_type": "mt"}])
    _w(pr / "multi3drefer.jsonl", [
        {"id": "scene0001_00|0", "point_indices": list(range(54)), "point_groups": [list(range(27)),
                                                                                     list(range(27, 54))]},
        {"id": "scene0002_00|1", "point_indices": []},
        {"id": "scene0002_00|2", "point_indices": list(range(27, 54))},
        {"id": "scene0001_00|3", "point_indices": list(range(54))}])      # union: one box over both objects
    return gt, pr, sc


def _fake_judge(scores):
    calls = []

    def transport(url, body, headers, timeout):
        calls.append(body)
        user = body["messages"][1]["content"]
        assert body["messages"][0]["content"] == J.MSQA_JUDGE_PROMPT
        assert user.startswith("Question: jq") and "\nAnswer: " in user and "\nGround Truth: " in user
        q = user.split("\n")[0].split("jq")[1]
        return {"choices": [{"message": {"content": scores[int(q)]}}]}
    return transport, calls


def test_grade_end_to_end(run_dir):
    gt, pr, sc = _fixture(run_dir)
    tr, calls = _fake_judge(["5", "Score: 4", "1", "no number"])
    cfg = J.JudgeConfig(base_url="http://127.0.0.1:9/v1", model="fake")
    out = run_dir / "out"
    s = G.grade(gt, pr, out, subset="predicted", scenes=str(sc), judge=cfg, judge_transport=tr, n_boot=200,
                log=lambda m: None)
    B = s["benches"]
    m = lambda b, k: B[b]["metrics"][k]["value"]      # noqa: E731
    assert m("scanqa", "EM@1") == pytest.approx(0.5) and m("scanqa", "EM-R@1") == pytest.approx(0.75)
    assert m("sqa3d", "EM@1") == pytest.approx(0.5) and m("sqa3d", "EM-R@1") == pytest.approx(0.75)
    assert m("real3dqa", "EM") == pytest.approx(0.5)
    # MSQA: scores 5, 4, 1 and one reply without a number (retried once, then unscored -> counted as 1)
    assert m("msqa", "GPT-score") == pytest.approx((1 + 0.75 + 0 + 0) / 4)
    assert B["msqa"]["counts"]["n_judge_unscored"] == 1 and len(calls) == 5
    assert m("msqa", "EM-R") == pytest.approx(0.5) and B["msqa"]["counts"]["n_empty_pred"] == 1
    assert m("relspatialqa", "acc") == pytest.approx(0.5) and B["relspatialqa"]["metrics"]["acc"]["unit"] == "group"
    assert m("relspatialqa", "EM-R") == pytest.approx(0.75)
    assert m("absspatialqa", "acc") == pytest.approx(0.5)
    assert m("pope", "accuracy") == pytest.approx(0.25)
    assert m("pope", "accuracy (clean)") == pytest.approx(1 / 3)
    conf = B["pope"]["tables"]["confusion"]["all"]
    assert (conf["TP"], conf["FP"], conf["TN"], conf["FN"]) == (1, 2, 0, 1)
    assert m("scanrefer", "Acc@0.25") == pytest.approx(0.5) and m("scanrefer", "Acc@0.5") == pytest.approx(0.5)
    # multi3drefer: groups -> 1.0; zero target, none predicted -> 1.0; single exact -> 1.0; one union box over
    # two objects (IoU 1/3 with each cube) -> TP 1 of (1 pred + 2 gt) -> F1 2/3 at 0.25, 0 at 0.5
    assert m("multi3drefer", "F1@0.25") == pytest.approx((3 + 2 / 3) / 4)
    assert m("multi3drefer", "F1@0.5") == pytest.approx(3 / 4)
    assert B["multi3drefer"]["tables"]["by_eval_type"]["zt_wo_d"]["F1@0.25"] == 1.0
    if coco.coco_available()[0]:
        assert B["scan2cap"]["counts"]["n_iou_ge_0.5"] == 3
        assert B["scan2cap"]["metrics"]["CIDEr@0.5"]["primary"]
        assert B["scanqa"]["metrics"]["CIDEr"]["note"].startswith("subset CIDEr")
    md = (out / "report.md").read_text()
    assert "| 3D-POPE | **accuracy** | 25.0 |" in md and "github.com/3dlg-hcvc/multi3drefer" in md
    js = json.loads((out / "judge_scores.json").read_text())
    assert js["scores"]["m0"] == 5 and js["scores"]["m3"] is None
    # second run: everything scored is cached, only the unscored item is asked again
    tr2, calls2 = _fake_judge(["5", "4", "1", "2"])
    s2 = G.grade(gt, pr, out, subset="predicted", scenes=str(sc), judge=cfg, judge_transport=tr2, n_boot=50,
                 benches=["msqa"], log=lambda m: None)
    assert len(calls2) == 1
    assert s2["benches"]["msqa"]["metrics"]["GPT-score"]["value"] == pytest.approx((1 + 0.75 + 0 + 0.25) / 4)


def test_grade_subset_and_missing(run_dir):
    gt, pr, sc = _fixture(run_dir)
    _w(pr / "sqa3d.jsonl", [{"id": "s0", "answer": "Yes"}])
    with pytest.raises(G.GradeError, match="no prediction"):
        G.grade(gt, pr, run_dir / "o1", benches=["sqa3d"], n_boot=10, log=lambda m: None)
    s = G.grade(gt, pr, run_dir / "o2", benches=["sqa3d"], allow_missing=True, n_boot=10, log=lambda m: None)
    assert s["benches"]["sqa3d"]["metrics"]["EM@1"]["value"] == pytest.approx(0.25)
    assert s["meta"]["missing_scored_empty"] == {"sqa3d": 3}
    sub = run_dir / "sub.json"
    sub.write_text(json.dumps({"items": [{"bench": "sqa3d", "id": "s0"}]}))
    s = G.grade(gt, pr, run_dir / "o3", subset=str(sub), n_boot=10, log=lambda m: None)
    assert list(s["benches"]) == ["sqa3d"] and s["benches"]["sqa3d"]["n_items"] == 1
    sub.write_text(json.dumps({"sqa3d": ["s0", "nope"]}))
    with pytest.raises(G.GradeError, match="not in the GT"):
        G.grade(gt, pr, run_dir / "o4", subset=str(sub), n_boot=10, log=lambda m: None)
    s = G.grade(gt, pr, run_dir / "o5", benches=["msqa"], subset="predicted", n_boot=10, log=lambda m: None)
    assert s["benches"]["msqa"]["metrics"]["GPT-score"]["value"] is None


def test_grade_cli(run_dir, capsys):
    gt, pr, sc = _fixture(run_dir)
    rc = G.main(["--gt", str(gt), "--preds", str(pr), "--out", str(run_dir / "o"), "--subset", "predicted",
                 "--bench", "pope", "absspatialqa", "--n-boot", "20"])
    assert rc == 0 and (run_dir / "o" / "scores.json").is_file()
    assert G.main(["--gt", str(gt), "--preds", str(pr), "--out", str(run_dir / "o"), "--subset", "nosuch"]) == 2


def test_judge_guards():
    with pytest.raises(J.JudgeError, match="not local"):
        J.judge_items([{"id": "a", "question": "q", "answer": "a", "gt": "g"}],
                      J.JudgeConfig(base_url="https://api.example.com/v1"), transport=lambda *a: {})
    with pytest.raises(J.JudgeError, match="call cap"):
        J.judge_items([{"id": str(i), "question": "q", "answer": str(i), "gt": "g"} for i in range(3)],
                      J.JudgeConfig(base_url="http://localhost:1/v1", max_calls=2),
                      transport=lambda *a: {"choices": [{"message": {"content": "3"}}]})
    assert J.extract_score("Score: 4 (minor)") == 4 and J.extract_score("none") is None
    assert J.user_message("Q", "A", "G") == "Question: Q\nAnswer: A\nGround Truth: G"
    assert J.MSQA_JUDGE_PROMPT.startswith("Score open-ended answers from 1 to 5")
    assert J.MSQA_JUDGE_PROMPT.endswith("Output only the score.")


def test_judge_key_from_named_env(monkeypatch):
    seen = {}

    def tr(url, body, headers, timeout):
        seen.update(headers)
        return {"choices": [{"message": {"content": "5"}}]}
    monkeypatch.setenv("MY_JUDGE_KEY", "k-123")
    s, st = J.judge_items([{"id": "a", "question": "q", "answer": "a", "gt": "g"}],
                          J.JudgeConfig(base_url="http://127.0.0.1:1/v1", key_env="MY_JUDGE_KEY"), transport=tr)
    assert s == {"a": 5} and seen["Authorization"] == "Bearer k-123" and "k-123" not in json.dumps(st)
    monkeypatch.delenv("MY_JUDGE_KEY")
    with pytest.raises(J.JudgeError, match="empty"):
        J.judge_items([], J.JudgeConfig(base_url="http://127.0.0.1:1/v1", key_env="MY_JUDGE_KEY"), transport=tr)


def test_point_groups_from_run_and_export(run_dir):
    runs = run_dir / "runs"
    rd = P.run_dir_of(runs, "multi3drefer", "scene0001_00|7")
    (rd / "artifacts").mkdir(parents=True)
    np.save(rd / "artifacts" / "g1.npy", np.array([3, 4]))
    np.save(rd / "artifacts" / "g2.npy", np.array([9]))
    np.save(rd / "artifacts" / "a.npy", np.array([1]))
    (rd / "artifacts" / "answer.json").write_text(json.dumps({"grounding": [
        {"role": "target", "point_ids": "artifacts/g1.npy"}, {"role": "anchor", "point_ids": "artifacts/a.npy"},
        {"role": "target", "point_ids": "artifacts/g2.npy"}]}))
    assert rd.name == "scene0001_00%7C7"
    assert P.point_groups_from_run(rd) == [[3, 4], [9]]
    assert P.point_groups_from_run(run_dir / "nope") is None
    src = run_dir / "src"
    _w(src / "multi3drefer.jsonl", [{"id": "scene0001_00|7", "point_indices": [9, 3, 4], "run_id": "x"},
                                    {"id": "scene0001_00|8", "point_indices": [1]}])
    _w(src / "scanqa.jsonl", [{"id": "q", "prediction": {"answer": "Brown"}, "status": "success"}])
    st = P.export(src, run_dir / "out", runs)
    assert st["multi3drefer"] == {"rows": 2, "groups_added": 1, "groups_mismatch": 0, "no_run": 1,
                                  "multi_object": 1}
    rows = P.read_jsonl(run_dir / "out" / "multi3drefer.jsonl")
    assert rows[0] == {"id": "scene0001_00|7", "point_indices": [9, 3, 4], "point_groups": [[3, 4], [9]]}
    assert P.read_jsonl(run_dir / "out" / "scanqa.jsonl") == [{"id": "q", "answer": "Brown"}]


def _scannet_scan():
    try:
        from pcharness.data import roots
        d = roots()["scannet_scans"] / "scene0011_00"
    except Exception:  # noqa: BLE001 - no data configuration on this machine
        return None
    return d if (d / "scene0011_00.aggregation.json").is_file() else None


@pytest.mark.skipif(_scannet_scan() is None, reason="ScanNet scans not available")
def test_scannet_scene_source_aligned_boxes():
    from pcharness.data.scannet import ScanNetAdapter
    from pcharness.eval.bench.metrics import boxes

    xyz, inst = G.ScanNetScenes().get("scene0011_00")
    assert len(xyz) == len(inst) and (inst >= 0).any()
    raw = ScanNetAdapter().load("scene0011_00", aligned=False, write_sidecar=False).xyz
    assert np.abs(xyz - raw).max() > 1e-3                      # boxes live in the axis-aligned frame
    oid = int(inst[inst >= 0][0])
    bx = boxes.object_box(xyz, inst, oid)
    assert bx is not None and (bx[1] >= bx[0]).all()
