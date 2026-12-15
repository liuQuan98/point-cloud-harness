"""End to end with the mock LLM (zero API calls): ``pch run --llm mock:FILE`` on synthetic:boxes3, track T1.
The scripted agent draws ``select.region`` around the red box in the initial top view, then grounds the preview
with ``answer.final``. The grounding is saved as ``sel:n`` and holds the red box's visible points, nothing else."""

from __future__ import annotations

import json

import numpy as np
import pytest
from ag_helpers import observations

from pcharness.cli.main import main

RED = np.arange(3000, 4500)   # boxes3 red box (pcharness/scene/fixtures.py)


@pytest.fixture(autouse=True)
def _no_live_llm(monkeypatch):
    import pcharness.llm.client as client

    def boom(*a, **k):
        raise AssertionError("LLMClient must not be constructed in mock episodes")
    monkeypatch.setattr(client.LLMClient, "__init__", boom)


def _run(run_dir, name, lines):
    script = run_dir / f"{name}.txt"
    script.write_text("\n".join(lines) + "\n", encoding="utf-8")
    run = run_dir / name
    code = main(["run", "--scene", "synthetic:boxes3", "--track", "T1", "--task", "Ground the red box.",
                 "--llm", f"mock:{script}", "--run-dir", str(run), "--no-sheet", "--max-requests", "4",
                 "--first-view", "default"])   # the script draws on the default top view r:1
    return code, run


FINAL = ('answer.final {"answer":"The red box.","grounding":[{"handle":"prev:1","role":"target"}],"confidence":0.6,'
         '"limitations":"Visible points from one top view only."}')


def test_mock_episode_region_then_final(run_dir):
    # 1. a dry episode (abstain at once) to see the initial top view r:1 the scripted agent will draw on
    code, dry = _run(run_dir, "dry", ['answer.final {"answer":"-","grounding":[],"confidence":0,'
                                      '"limitations":"dry run","abstain":true}'])
    assert code == 0
    with np.load(dry / "renders" / "r0001_ids.npz") as z:
        ids = z["ids"]
    ys, xs = np.nonzero(np.isin(ids, RED))
    box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    # 2. the real episode: region on r:1, then the final answer grounded on the preview
    region = f'select.region {{"render_id":"r:1","box":{json.dumps(box)}}}'
    code, run = _run(run_dir, "region", [region, FINAL])
    assert code == 0
    obs = observations(run)
    o = next(x for x in obs if x.get("action_id") == "a:1")
    assert o["status"] == "ok" and o["created"] == ["prev:1"]
    res = o["result"]
    assert res["snap"] == "none" and res["region"] == "box" and res["render_id"] == "r:1"
    sub = ids[box[1]:box[3] + 1, box[0]:box[2] + 1]
    want = np.unique(sub[sub >= 0])
    assert res["n_active"] == len(want) and res["n_visible_px"] == int((sub >= 0).sum())
    assert res["text"].startswith(f"Selected the {len(want)} visible points inside the box on r:1")
    answer = json.loads((run / "artifacts" / "answer.json").read_text())
    g = answer["grounding"]
    assert len(g) == 1 and g[0]["role"] == "target" and g[0]["source"] == "prev:1" and g[0]["handle"] == "sel:1"
    assert g[0]["n_active"] == len(want)
    # the saved grounding selection holds exactly the region's visible hits, all of them red-box points here
    saved = np.load(run / g[0]["point_ids"])
    assert np.array_equal(np.sort(saved), want) and np.isin(saved, RED).all()
    run_json = json.loads((run / "run.json").read_text())
    assert run_json["contracts_version"] == "contracts/0.12" and run_json["outcome"]["outcome"] == "answer"
    assert "select.region" in run_json["tools_enabled"]
