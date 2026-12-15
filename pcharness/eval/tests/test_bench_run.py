"""The benchmark runner on the hand-made original-format files: dry run without any key, call gate, mock end to
end (scenes under neutral ids, predictions, resume), leak check of everything sent to the model, task errors."""

from __future__ import annotations

import json
import re
from urllib.parse import unquote

import numpy as np
import pytest
from bench_fixtures import SCANS

from pcharness.eval.bench import loaders as L
from pcharness.eval.bench import run as R
from pcharness.eval.bench.answer import extract_prediction, parse, unwrap
from pcharness.eval.bench.expio import latest_rows, read_experiment, read_results

ROUTE = "example-route"   # any name that is not mock:/replay: counts as a live route


@pytest.fixture(autouse=True)
def _no_live_llm(monkeypatch):
    monkeypatch.setenv("PCH_LLM_NO_NETWORK", "1")
    import pcharness.llm.client as client

    def boom(*a, **k):
        raise AssertionError("LLMClient must not be constructed in benchmark runner tests")
    monkeypatch.setattr(client.LLMClient, "__init__", boom)


def _all_rows() -> list[dict]:
    return [{"bench": b, "id": r["id"]} for b in L.BENCHES for r in L.gt_rows(b)]


def _cfg(out_root, **kw) -> R.BenchRunConfig:
    base = dict(exp="t1", llm=R.MOCK_BUILTIN, selection={"mode": "sample", "n": 1, "seed": 0, "scan2cap_min_iou": 0.5},
                benches=tuple(L.BENCHES), out_root=out_root)
    base.update(kw)
    return R.BenchRunConfig(**base)


def test_safe_name_is_reversible_and_path_safe():
    for i in ("scene0001_00|1|0", "scene0353_00$random_template_1$2", "val-scene0011-2-3", "a/b", ".."):
        s = R.safe_name(i)
        assert unquote(s) == i and not set(s) & set("|$/\\:*?\"<>") and s not in (".", "..")


def test_answer_parsing():
    assert unwrap('```\nAnswer: "brown chair".\n```') == "brown chair"
    assert parse("caption", "a  chair\n next to it.") == ("a chair next to it", "valid")
    assert parse("yesno", "Maybe") == ("Maybe", "invalid") and parse("mc", "(B)")[1] == "valid"


def test_dry_run_without_llm_or_key(bench_data, run_dir, capsys, monkeypatch):
    monkeypatch.delenv("PCH_API_KEY_FILE", raising=False)
    args = ["--bench", "all", "--sample", "1", "--out-root", str(run_dir / "out")]
    assert R.main(args + ["--dry-run"]) == 0
    err = capsys.readouterr().err
    assert "planning only" in err and "total" in err and "scanrefer" in err
    assert not (run_dir / "out").exists()
    with pytest.raises(SystemExit):
        R.main(args)                                            # --exp/--llm required unless --dry-run


def test_call_gate(bench_data, run_dir, capsys):
    args = ["--exp", "c1", "--bench", "all", "--sample", "1", "--llm", ROUTE, "--out-root", str(run_dir)]
    assert R.main(args) == 2                                    # no --confirm-calls
    assert R.main(args + ["--confirm-calls", "0"]) == 2
    assert R.main(args + ["--dry-run"]) == 0
    assert R.main(args + ["--dry-run", "--max-requests", "11"]) == 1
    assert not (run_dir / "c1").exists()
    err = capsys.readouterr().err
    n = len(R.selection_rows("all", sample_n=1, seed=0)[0])
    assert f"model-visible cap 10/item): {15 * n}" in err and "refusing to start a live batch" in err
    assert "--max-requests must be 1..10" in err


def test_mock_end_to_end_and_resume(bench_data, run_dir):
    tasks = R.tasks_for(_all_rows())
    items = [R.BenchItem(t) for t in tasks]
    cfg = _cfg(run_dir)
    exp = run_dir / "t1"
    logs: list[str] = []
    assert R.run_bench(cfg, items, log=logs.append) == 0
    rows = read_results(exp)
    assert [r["run_key"] for r in rows] == [it.key for it in items]
    assert all(r["status"] == "done" and r["outcome"] == "answer" for r in rows), [r.get("reason") for r in rows]
    by = {r["bench"] + "/" + r["item_id"]: r for r in rows}
    run = json.loads((exp / by[f"scan2cap/{SCANS[0]}|1"]["run_dir"] / "run.json").read_text())
    assert run["config"]["front_end"] == R.FRONT_END and run["config"]["given"]["handle"] == "obj:1"
    assert run["scene"]["scene_id"].startswith("scannet_neutral:scene-")
    sit = json.loads((exp / by["sqa3d/220602000002"]["run_dir"] / "run.json").read_text())
    assert sit["config"]["ego_pose"]["yaw_deg"] == -90.0
    preds = R.read_preds(exp / R.PRED_DIR)
    assert set(preds) == set(L.BENCHES)
    assert preds["scanqa"]["val-scene0011-0"] == {"id": "val-scene0011-0", "answer": "white"}
    assert preds["absspatialqa"]["val-scene0011-2"]["answer"] == "B"
    ref = preds["scanrefer"][f"{SCANS[0]}|1|0"]
    assert set(ref) == {"id", "point_indices", "point_groups"}
    assert sorted({i for g in ref["point_groups"] for i in g}) == ref["point_indices"]
    items_rows = [json.loads(x) for x in (exp / R.ITEMS_FILE).read_text().splitlines()]
    assert len(items_rows) == len(items) and all(r["status"] == "success" for r in items_rows)
    # the given object is the Scan2Cap proposal (proposal 1 of the fixture file: vertices 4 and 5)
    assert run["config"]["given"]["n_points"] == 2 and run["config"]["given"]["source"] == "Mask3D proposal 1"
    # resume: nothing left; a changed locked field is refused
    logs.clear()
    assert R.run_bench(cfg, items, log=logs.append) == 0 and "nothing to run" in logs
    assert R.run_bench(_cfg(run_dir, max_requests=5), items, log=logs.append) == 1
    lines = (exp / "results.jsonl").read_text().splitlines(keepends=True)
    (exp / "results.jsonl").write_text("".join(lines[:-1]))
    logs.clear()
    assert R.run_bench(cfg, items, log=logs.append) == 0
    assert any("1 to run" in m for m in logs) and (exp / f"{items[-1].key}.incomplete-1").is_dir()
    assert len(latest_rows(exp)) == len(items) and read_experiment(exp)["format"] == R.FORMAT


def test_agent_never_sees_scan_names(bench_data, run_dir):
    """Every message sent to the model is free of ScanNet scan names, item ids and benchmark names."""
    from pcharness.agent import ScriptPolicy
    from pcharness.agent.backends import run_budget
    from pcharness.llm import MockLLM

    seen: list[str] = []

    def factory(item, mr, mi):
        pol = ScriptPolicy(R.MOCK_SCRIPTS[{"caption": "caption.txt", "refer": "refer.txt", "mc": "mc.txt",
                                           "yesno": "yesno.txt"}.get(item.task.answer_kind, "situated_qa.txt")])

        def fn(messages):
            seen.append("\n".join(m.text() for m in messages))
            return pol(messages)
        return MockLLM(fn, budget=run_budget(mr, mi), max_attempts=1)

    items = [R.BenchItem(t) for t in R.tasks_for(_all_rows())]
    assert R.run_bench(_cfg(run_dir, exp="leak"), items, log=lambda m: None, llm_factory=factory) == 0
    text = "\n".join(seen)
    assert "scene-" in text
    assert not re.search(r"scene[0-9]{4}_[0-9]{2}", text)
    for it in items:
        if len(it.task.item_id) >= 6:
            assert it.task.item_id not in text, it.task.item_id
    for b in L.BENCHES:
        assert b not in text.lower(), b


def test_task_errors_recorded(bench_data, run_dir, monkeypatch):
    rows = [{"bench": "scanqa", "id": "val-scene0011-0"}, {"bench": "pope", "id": "no-such-item"}]
    bad: list[dict] = []
    tasks = R.tasks_for(rows, errors=bad)
    assert [t.item_id for t in tasks] == ["val-scene0011-0"] and bad[0]["id"] == "no-such-item"
    with pytest.raises(KeyError):
        R.tasks_for(rows)
    assert R.run_bench(_cfg(run_dir, exp="te"), [R.BenchItem(t) for t in tasks], log=lambda m: None,
                       task_errors=bad) == 0
    last = latest_rows(run_dir / "te")
    assert last["pope/no-such-item"]["status"] == "task_error" and last["scanqa/val-scene0011-0"]["status"] == "done"


def test_mask3d_refusal_without_cache(bench_data, run_dir, monkeypatch):
    monkeypatch.setenv("PCH_MASK3D_CACHE", str(run_dir / "empty_cache"))
    items = [R.BenchItem(t) for t in R.tasks_for([{"bench": "scanqa", "id": "val-scene0011-0"}])]
    logs: list[str] = []
    assert R.run_bench(_cfg(run_dir, exp="m3", proposal_mask3d="labels"), items, dry_run=True, log=logs.append) == 1
    assert any("no cached masks of the own pipeline" in m for m in logs)
    # the proposals source has a file for this scan
    logs.clear()
    assert R.run_bench(_cfg(run_dir, exp="m3", proposal_mask3d="labels", mask3d_source="proposals"), items,
                       dry_run=True, log=logs.append) == 0


def test_extract_prediction_groups(run_dir):
    d = run_dir / "r"
    (d / "artifacts").mkdir(parents=True)
    np.save(d / "artifacts" / "g1.npy", np.array([5, 3, 3]))
    np.save(d / "artifacts" / "g2.npy", np.array([9, 5]))
    (d / "artifacts" / "answer.json").write_text(json.dumps({"answer": "x", "grounding": [
        {"role": "target", "point_ids": "artifacts/g1.npy"}, {"role": "context", "point_ids": "artifacts/g2.npy"},
        {"role": "target", "point_ids": "artifacts/g2.npy"}]}))
    p = extract_prediction(d, "i", "refer")
    assert p == {"id": "i", "point_indices": [3, 5, 9], "point_groups": [[3, 5], [5, 9]]}
    assert extract_prediction(run_dir / "none", "i", "refer") is None


def test_real_subset_dry_run(capsys):
    """The published subset plans 993 items from the original downloads, with no key and no network."""
    try:
        ok = L.data_path(L.SCANS_KEY).is_dir() and all(L.available(b) for b in L.BENCHES)
    except (KeyError, ValueError):
        ok = False
    if not ok:
        pytest.skip("benchmark downloads not configured")
    assert R.main(["--dry-run", "--subset", "release_v1"]) == 0
    assert re.search(r"total\s+993 items", capsys.readouterr().err)
