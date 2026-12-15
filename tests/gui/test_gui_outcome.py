"""The outcome panel view-model per case (grounding, QA, abstention, no answer, cancelled, failed; END pose), and the
+/- point-size keys."""

from __future__ import annotations

import pytest
from gui_helpers import FINAL, PICK, SAVE, agent_episode, fake_engine, real_engine

from pcharness.gui.outcome import BANNER_RGB, build_outcome, family_of
from pcharness.gui.viewmodel import PointSize, ReplayModel, WorkspaceModel


def _model(run_dir, lines, **kw):
    agent_episode(run_dir, kw.pop("engine", fake_engine), lines, **kw)
    return ReplayModel(run_dir).model


def test_family_of():
    assert family_of("calibration-find-590775d17271") == "find"
    assert family_of("dev-edit_move-0123456789ab") == "edit_move"
    assert family_of(None) is None and family_of("free text") is None


def test_running_has_no_outcome():
    m = WorkspaceModel()
    m.apply({"seq": 0, "run_id": "r", "t": 0.0, "type": "run_started", "action_id": None, "payload": {"task": "x"}})
    assert build_outcome(m) is None


def test_grounding_case(run_dir):
    m = _model(run_dir, [PICK, SAVE, FINAL])
    ov = build_outcome(m, "find")
    assert ov.banner == "FINISHED" and ov.banner_rgb == BANNER_RGB["FINISHED"] and ov.kind == "grounding"
    assert ov.headline == "the seed point" and ov.confidence == 0.5 and ov.limitations == "mock"
    g = ov.grounding[0]
    assert (g.role, g.handle, g.hypothesis) == ("target", "sel:1", "'seed'") and g.n_points >= 1
    assert g.point_ids.endswith(".npy") and g.box is not None and len(g.dims) == 3
    lines = ov.lines()
    assert "Confidence: 50%" in lines and any(x.startswith("  target: 'seed' (sel:1)") for x in lines)
    assert ov.finish_pose == m.poses[-1] and ov.finish_pose is not None
    assert any("yellow ball marks the final view" in x for x in lines)
    # without a family, grounding entries still make it the grounding case
    assert build_outcome(m).kind == "grounding"


def test_auto_saved_candidate_source_and_unlabelled(run_dir):
    """A candidate grounded directly is saved as sel:n with ``source``; no label -> unlabelled."""
    lines = ['candidate.propose {"scale":"coarse"}',
             'answer.final {"answer":"that table","grounding":[{"handle":"ps:1/c:1","role":"target"}],'
             '"confidence":0.6,"limitations":"none"}']
    m = _model(run_dir, lines, engine=real_engine("table_chairs"))
    ov = build_outcome(m, "find")
    g = ov.grounding[0]
    assert g.source == "ps:1/c:1" and g.hypothesis == "unlabelled" and g.handle.startswith("sel:")
    assert "auto-saved from ps:1/c:1" in g.text()


def test_qa_case_answer_large(run_dir):
    final = ('answer.final {"answer":"4","grounding":[],"confidence":0.8,"limitations":"two chairs partly hidden"}')
    m = _model(run_dir, [final])
    ov = build_outcome(m, "count")
    assert ov.kind == "answer" and ov.headline == "4" and ov.grounding == []
    assert ov.lines()[:2] == ["Confidence: 80%", "Limitations: two chairs partly hidden"]
    assert build_outcome(m).kind == "answer"  # no grounding, no family -> QA case


def test_abstention(run_dir):
    final = ('answer.final {"answer":"unknown","grounding":[],"confidence":0.1,"limitations":"the board is not '
             'visible","abstain":true}')
    ov = build_outcome(_model(run_dir, [final]), "find")
    assert ov.banner == "FINISHED" and ov.abstained
    assert ov.headline == "The agent abstained: the board is not visible"
    assert not any(x.startswith("Confidence") for x in ov.lines())


def test_no_answer_failed_cancelled(run_dir):
    m = _model(run_dir / "na", ['view.orbit {"d_yaw_deg":10}'] * 3, max_requests=2)
    ov = build_outcome(m)
    assert ov.banner == "NO ANSWER" and ov.kind == "none" and "without an answer" in ov.headline
    m2 = _model(run_dir / "f", [PICK])  # the mock script runs out -> FAILED (infrastructure)
    ov2 = build_outcome(m2)
    assert ov2.banner == "FAILED" and ov2.banner_rgb == BANNER_RGB["FAILED"] and ov2.headline.startswith("Run failed")
    m3 = WorkspaceModel()
    m3.apply({"seq": 0, "run_id": "r", "t": 0.0, "type": "run_finished", "action_id": None,
              "payload": {"outcome": "cancelled", "reason": "cancelled by human", "state": "CANCELLED"}})
    ov3 = build_outcome(m3)
    assert ov3.banner == "CANCELLED" and ov3.headline == "Run cancelled (cancelled by human)."
    m4 = WorkspaceModel()
    m4.apply({"seq": 0, "run_id": "r", "t": 0.0, "type": "run_finished", "action_id": None,
              "payload": {"outcome": "budget_refused", "reason": "llm day budget exhausted"}})
    assert build_outcome(m4).banner == "NO ANSWER"


@pytest.mark.parametrize("keys,expect", [
    ([ord("+")], 3.0), ([ord("=")], 3.0), (["+"], 3.0), (["KP_ADD"], 3.0), ([ord("-")], 1.0), (["KP_SUBTRACT"], 1.0),
    ([ord("+")] * 20, 10.0), ([ord("-")] * 5, 1.0), ([ord("+"), ord("-"), ord("=")], 3.0),
])
def test_point_size_keys(keys, expect):
    ps = PointSize()
    for k in keys:
        assert ps.handle_key(k)
    assert ps.size == expect


def test_point_size_ignores_other_keys_and_accepts_open3d_keynames():
    import open3d.visualization.gui as gui

    ps = PointSize()
    assert not ps.handle_key(ord("a")) and not ps.handle_key("x") and ps.size == 2.0
    assert ps.handle_key(gui.KeyName.PLUS) and ps.handle_key(gui.KeyName.EQUALS) and ps.size == 4.0
    assert ps.handle_key(gui.KeyName.MINUS) and ps.size == 3.0
