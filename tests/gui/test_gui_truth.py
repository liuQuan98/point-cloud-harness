"""Ground truth of benchmark episodes in the GUI: the evaluator process (never imported by the GUI), the ground-truth
text and the plain verdict, finding a replayed run's benchmark experiment, ``pch gui --task-file/--task-id/--private``
settings, and isolation: with "Show ground truth" on, nothing of the ground truth reaches the run dir."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
from gui_helpers import REPO, egl_available, scripted_run, shared_offscreen, wait_for

from pcharness.gui.truth import TruthView, find_manifests, load_truth, load_verdict, verdict_text

TASK = "bench-open_qa-0123456789ab"
ITEM = "train-scene0000-7"
TASK_RECORD = {"task_id": TASK, "scene_ref": {"adapter": "synthetic", "scene_id": "boxes3", "load_opts": {}},
               "prompt": "What color is the box on the left?", "answer_kind": "open_qa", "template_id": "open_qa",
               "given_object": None, "ego_pose": None, "choices": None, "max_requests": 10, "bench": "scanqa",
               "item_id": ITEM, "question": "What color is the box on the left?"}
GT_ROW = {"bench": "scanqa", "id": ITEM, "scene": "scene0000_00", "question": "What color is the box on the left?",
          "answers": ["blue", "dark blue"]}
SCRIPT = ['view.orbit {"d_yaw_deg":30}',
          'answer.final {"answer":"Blue.","grounding":[],"confidence":0.6,"limitations":"by eye"}']


@pytest.fixture(scope="module")
def bench_exp():
    """A benchmark experiment layout: ``<exp>/tasks.jsonl``, ``<exp>/gt/scanqa.jsonl`` and one run dir
    ``<exp>/scanqa/<item>/`` (a scripted run on boxes3 whose ``run.json`` names the task)."""
    d = REPO / "outputs" / "pytest" / "gui_truth_bench"
    if d.exists():
        shutil.rmtree(d)
    exp = d / "exp"
    (exp / "gt").mkdir(parents=True)
    (exp / "tasks.jsonl").write_text(json.dumps(TASK_RECORD) + "\n", encoding="utf-8")
    (exp / "gt" / "scanqa.jsonl").write_text(json.dumps(GT_ROW) + "\n", encoding="utf-8")
    rd = scripted_run(exp / "scanqa" / ITEM, SCRIPT, task=TASK_RECORD["prompt"],
                      config={"task_id": TASK, "task": TASK_RECORD["prompt"]})
    return exp, rd


def test_gui_package_never_imports_eval():
    import ast
    from pathlib import Path

    for path in Path(REPO / "pcharness" / "gui").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                assert not any(n.startswith("pcharness.eval") for n in names), path


def test_find_manifests_from_the_run_dir(bench_exp, run_dir):
    exp, rd = bench_exp
    assert find_manifests(TASK, rd) == (exp / "tasks.jsonl", exp)
    assert find_manifests("bench-open_qa-000000000000", rd) is None
    assert find_manifests(None, rd) is None and find_manifests(TASK, None) is None
    lone = run_dir / "elsewhere" / "run"
    lone.mkdir(parents=True)
    assert find_manifests(TASK, lone) is None


@pytest.mark.needs_eval
def test_truth_and_verdict_through_the_evaluator_process(bench_exp, run_dir):
    exp, rd = bench_exp
    tv = load_truth(exp / "tasks.jsonl", TASK, exp)
    assert tv.family == "scanqa" and tv.answer == ["blue", "dark blue"] and tv.roles == {}
    assert tv.lines() == ["Ground truth: blue / dark blue"]
    v = load_verdict(exp / "tasks.jsonl", TASK, exp, rd)
    assert v["correct"] is True and v["outcome"] == "answer" and v["answer_text"] == "Blue"
    assert verdict_text(v) == "Correct: exact match with a reference answer."
    from pcharness.gui.truth import TruthError

    with pytest.raises(TruthError):
        load_truth(exp / "tasks.jsonl", "bench-open_qa-000000000000", exp)
    # a run without an answer, and one that did not finish normally
    noans = run_dir / "noans"
    shutil.copytree(rd, noans)
    (noans / "artifacts" / "answer.json").unlink()
    assert verdict_text(load_verdict(exp / "tasks.jsonl", TASK, exp, noans)) == "Wrong: no answer was given."
    cut = run_dir / "cut"
    shutil.copytree(rd, cut)
    m = json.loads((cut / "run.json").read_text())
    m["outcome"] = {"outcome": "cancelled"}
    (cut / "run.json").write_text(json.dumps(m))
    assert verdict_text(load_verdict(exp / "tasks.jsonl", TASK, exp, cut)).startswith("Not scored")


def test_truth_lines():
    mk = lambda ans, roles=None: TruthView("t", "scanqa", ans, roles or {})
    assert mk(["two", "2"]).lines() == ["Ground truth: two / 2"]
    assert mk(None, {"target": [np.arange(5)]}).lines() == ["Ground truth: the target object",
                                                           "  GT target: 1 instance(s), 5 points (green, with box)"]
    assert mk("yes").lines()[0] == "Ground truth: yes"
    tv = mk(None, {"target": [np.array([0, 2])]})
    xyz = np.array([[0.0, 0, 0], [5, 5, 5], [1, 2, 3]])
    assert tv.boxes(xyz) == [("target", {"min": [0.0, 0.0, 0.0], "max": [1.0, 2.0, 3.0]})]
    assert tv.all_ids().tolist() == [0, 2]


@pytest.mark.parametrize("score,text", [
    ({"outcome": "answer", "correct": True, "verdict_text": "Correct: box IoU 0.62 (counts at 0.25 and 0.5)."},
     "Correct: box IoU 0.62 (counts at 0.25 and 0.5)."),
    ({"outcome": "answer", "correct": True}, "Correct."),
    ({"outcome": "answer", "correct": False}, "Wrong answer."),
    ({"outcome": "answer", "correct": False, "abstain": True}, "Wrong: the agent abstained."),
    ({"outcome": "no_answer", "correct": False}, "Wrong: no answer was given."),
    ({"outcome": "failed", "infra_failed": True}, "Not scored: the run did not finish normally (failed)."),
])
def test_verdict_text(score, text):
    assert verdict_text(score) == text


def test_cli_gui_task_settings(bench_exp, run_dir):
    from pcharness.cli.main import _gui_settings, build_parser

    exp, rd = bench_exp
    p = build_parser()
    # replay: the benchmark task file only serves the ground-truth view (not read as an agent-safe task)
    st = _gui_settings(p.parse_args(["gui", "--replay", str(rd), "--task-file", str(exp / "tasks.jsonl"),
                                     "--task-id", TASK, "--private", str(exp)]))
    assert st["task_id"] is None and st["scene"] is None
    with pytest.raises(ValueError):
        _gui_settings(p.parse_args(["gui", "--task-file", str(exp / "tasks.jsonl")]))
    with pytest.raises(FileNotFoundError):
        _gui_settings(p.parse_args(["gui", "--replay", str(rd), "--task-file", str(exp / "tasks.jsonl"),
                                    "--task-id", TASK, "--private", str(run_dir / "missing")]))
    # live: an agent-safe task file sets scene, prompt, track, views and budget
    tf = run_dir / "tasks.jsonl"
    tf.write_text(json.dumps({"task_id": "demo-1", "scene_ref": {"adapter": "synthetic", "scene_id": "boxes3",
                                                                 "load_opts": {}},
                              "prompt": "How far apart are the blue and red boxes?", "track": "T1", "edit": False,
                              "initial_views": [{"preset": "top", "projection": "ortho", "cutaway": "auto"},
                                                {"preset": "oblique"}],
                              "budget": {"max_requests": 10, "max_images": 12}}) + "\n")
    st = _gui_settings(p.parse_args(["gui", "--task-file", str(tf), "--task-id", "demo-1"]))
    assert st["scene"] == "synthetic:boxes3" and st["task_id"] == "demo-1" and st["track"] == "T1"
    assert "far apart" in st["task"] and st["initial_views"][0].get("cutaway") == "auto"
    assert st["max_requests"] == 10 and not st["edit"]
    st2 = _gui_settings(p.parse_args(["gui", "--task-file", str(tf), "--task-id", "demo-1", "--max-requests", "3",
                                      "--edit"]))
    assert st2["max_requests"] == 3 and st2["edit"]


@pytest.mark.needs_eval
@pytest.mark.skipif(not egl_available(), reason="no headless EGL for Open3D OffscreenRenderer here")
def test_replay_finds_the_experiment_shows_truth_and_verdict(bench_exp, monkeypatch):
    """Replay of a benchmark run without --task-file/--private: the experiment is found from the run dir, the
    ground truth and the verdict show, and nothing is written to the run dir."""
    from test_gui_app import _fake_gui

    import pcharness.cli.session as session
    from pcharness.gui import app as app_mod
    from pcharness.gui.controller import GuiConfig, MainThreadQueue
    from pcharness.scene import SceneStore, fixtures

    exp, rd = bench_exp
    before = {p: p.stat().st_mtime_ns for p in rd.rglob("*") if p.is_file()}
    monkeypatch.setattr(session, "load_store", lambda scene, voxel_m=None: SceneStore(fixtures.make("boxes3"), seed=0))
    g, _ = _fake_gui()
    q = MainThreadQueue()
    app = app_mod.GuiApp(GuiConfig(scene="auto"), str(rd), gui=g, post=q, scene=shared_offscreen().scene)
    assert app.task_file == str(exp / "tasks.jsonl") and app.private_dir == str(exp)
    assert app.chk_gt.visible and not app.chk_gt.checked
    app.chk_gt.checked = True
    app._load_truth(wait=True)
    q.pump()
    assert app.truth is not None and "blue / dark blue" in app.lbl_gt.text
    app._request_verdict(wait=True)
    assert wait_for(lambda: app.verdict is not None, q, timeout=120)
    app._refresh()
    assert app.lbl_verdict.visible and app.lbl_verdict.text.startswith("Correct: exact match")
    after = {p: p.stat().st_mtime_ns for p in rd.rglob("*") if p.is_file()}
    assert after == before
