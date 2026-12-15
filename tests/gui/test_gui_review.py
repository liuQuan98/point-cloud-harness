"""Review workflow (front ends): the full dataset question in the plain header, the refer outcome, every narrate
template rendered with realistic arguments, the given object's outline in plain steps and its cyan in the human view,
the observer marker, the benchmark pack depth of Mask3D lookups, the printer and old-pack chat question, not-shown
renders, relative replay paths for the ground-truth bridge, the front-end first view and hygiene."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path

import numpy as np
import pytest
from gui_helpers import egl_available

from pcharness.contracts import Event
from pcharness.gui import narrate
from pcharness.gui.viewmodel import StepCard, WorkspaceModel, header_lines

# ------------------------------------------------------------------------------------------------ header
#: The longest AbsSpatialQA question (2673 items; val-scene0356-18), shape-for-shape: a long sentence
#: and four coordinate options, each on its own line.
ABS_Q = ("The black adjustable desk chair is pushed up under the desk table that is against the wall from the left "
         "side of the bed. What's the central coordinate of the the black adjustable desk chair.Please select the "
         "option closest to the black adjustable desk chair from the following coordinate options. Your answer can "
         "only be one of A, B, C, and D. \nA. (-0.21, 1.19, 0.42)\nB. (-0.35, 0.29, 0.00)\nC. (-0.55, -1.74, 0.95)\n"
         "D. (-1.67, -0.52, 0.63)\n")


def test_plain_header_keeps_every_option_of_the_longest_question():
    q = "Situation: I am sitting on the bed facing the window, with the lamp to my left.\n" + ABS_Q
    lines = header_lines(q, "FORMAT RULES ...\n" + q, verbose=False, width=40)
    assert lines[0].startswith("QUESTION: Situation:")
    assert len(lines) > 12                                   # the old cap cut the options here
    for opt in ("A. (-0.21, 1.19, 0.42)", "B. (-0.35, 0.29, 0.00)", "C. (-0.55, -1.74, 0.95)",
                "D. (-1.67, -0.52, 0.63)"):
        assert opt in lines, opt
    # verbose: the whole prompt, never cut either; notes (scene warning, Mask3D) stay visible in both views
    long_task = "\n".join(f"rule {i}" for i in range(60)) + "\n" + ABS_Q
    v = header_lines(q, long_task, verbose=True, width=40, notes=["Mask3D run (masks only, not used)"])
    assert v[0] == "TASK: rule 0" and "D. (-1.67, -0.52, 0.63)" in v and v[-1].startswith("Mask3D run")
    assert header_lines(None, "", verbose=False)[0].startswith("TASK: (no task yet")


# ------------------------------------------------------------------------------------------------ refer outcome
def _finished_model(tmp: Path, answer: dict, task_id: str) -> WorkspaceModel:
    (tmp / "artifacts").mkdir(parents=True, exist_ok=True)
    (tmp / "artifacts" / "answer.json").write_text(json.dumps(answer))
    m = WorkspaceModel(tmp)
    m.apply(Event(seq=0, t=0.0, run_id="r", type="run_finished", action_id=None,
                  payload={"outcome": "answer", "reason": "answer.final", "state": "FINISHED"}))
    return m


def test_refer_outcome_shows_the_grounding_not_the_answer_text(run_dir):
    from pcharness.gui.outcome import build_outcome, family_of

    assert family_of("bench-refer-0ed83d99ffd2") == "refer"
    g = [{"role": "target", "handle": "obj:1", "n_active": 812, "box": {"min": [0, 0, 0], "max": [1, 1, 1]}},
         {"role": "target", "handle": "prev:3", "n_active": 400, "box": None}]
    m = _finished_model(run_dir, {"answer": "the chair", "grounding": g, "confidence": 0.6}, "bench-refer-x")
    ov = build_outcome(m, "refer")
    assert ov.kind == "refer" and ov.headline == "Grounded 2 objects (1,212 points) as the target"
    lines = ov.lines()
    assert any("Only the grounding is scored" in x for x in lines)
    assert "Answer text (not scored): the chair" in lines and any("Grounding (red points" in x for x in lines)
    m2 = _finished_model(run_dir, {"answer": "x", "grounding": []}, "bench-refer-x")
    assert build_outcome(m2, "refer").headline.startswith("Nothing was grounded")
    # QA runs are unchanged: the answer text is the headline
    assert build_outcome(m, "open_qa").headline == "the chair"


# ------------------------------------------------------------------------------------------------ templates
INFO = {"obj:1": {"label": "board", "n_active": 2391}, "obj:2": {"name": "chair", "n_active": 300},
        "sel:2": {"name": "seed", "n_active": 12}}

#: (tool, args, result, created, status) for every template, several shapes each (vector focus, unnamed previews,
#: several grounding entries, object handles in inspect, empty results).
CASES = [
    ("view.preset", {"preset": "front", "focus": [1.0, 2.0, 0.5]}, {"given_visible_px": 120}, [], "ok"),
    ("view.preset", {"preset": "top"}, {}, [], "ok"),
    ("view.preset", {"preset": "oblique", "focus": "obj:1", "radius_m": 1.5}, {"given_mark": False}, [], "ok"),
    ("view.preset", {"preset": "left", "focus": "prev:2", "projection": "ortho"}, {"given_visible_px": 0}, [], "ok"),
    ("view.set", {"eye": [-2, -3, 2.5], "target": [0.5, 0.5, 0.4], "fov_v_deg": 45}, {"given_visible_px": 0}, [],
     "ok"),
    ("view.set", {"eye": [0, 0, 5], "target": [0, 0, 0], "ortho_height_m": 6}, {}, [], "ok"),
    ("view.orbit", {"d_yaw_deg": 90, "zoom": 1.5}, {"given_visible_px": 33}, [], "ok"),
    ("view.orbit", {"d_pitch_deg": -20}, {}, [], "ok"),
    ("view.orbit", {}, {}, [], "ok"),
    ("view.ego", {"d_yaw_deg": -30, "d_pitch_deg": -20}, {"given_visible_px": 5}, [], "ok"),
    ("view.ego", {}, {}, [], "ok"),
    ("view.crop", {"box": {"min": [0, 0, 0], "max": [1, 2, 1]}, "cutaway": "auto"}, {"hidden_points": 400}, [],
     "ok"),
    ("view.crop", {"clear": True}, {}, [], "ok"),
    ("select.pick", {"render_id": "r:5", "pixel": [320, 239]}, {"point_id": 1234, "xyz": [1, 2, 0.4]}, ["prev:1"],
     "ok"),
    ("select.pick", {"render_id": "r:5", "pixel": [3, 4]}, {}, [], "empty"),
    ("select.save", {"source": "prev:1", "name": "board", "label": "board"}, {"n_active": 2391}, ["obj:1"], "ok"),
    ("select.save", {"source": "ps:1/c:3", "name": "chair"}, {"n_active": 300}, ["sel:3"], "ok"),
    ("select.show", {"handles": ["obj:1", "prev:2"]}, {"handles": {"obj:1": {"visible_fraction": 0.7}}}, [], "ok"),
    ("candidate.propose", {"scale": "coarse"}, {"n_candidates": 240, "n_marked": 5}, ["ps:1"], "ok"),
    ("candidate.propose", {"scale": "mask3d", "region": "obj:1"}, {"n_candidates": 1}, ["ps:2"], "ok"),
    ("candidate.inspect", {"render_id": "r:5", "marks": [1, 2]},
     {"stats": {"ps:1/c:1": {"size_m": [1.6, 0.9, 0.73], "visible_fraction": 0.72}, "ps:1/c:2": {}}}, [], "ok"),
    ("candidate.inspect", {"handles": ["obj:1"]},
     {"stats": {"obj:1": {"size_m": [1.6, 0.05, 1.2], "planarity": 0.9}}}, [], "ok"),
    ("candidate.inspect", {"handles": ["prev:4"]}, {}, [], "ok"),
    ("candidate.children", {"handle": "ps:1/c:1"},
     {"children": [{"handle": "ps:2/c:1", "n": 400}, {"handle": "ps:2/c:2", "n": 10}]}, [], "ok"),
    ("candidate.children", {"handle": "ps:1/c:2"}, {}, [], "empty"),
    ("select.from_candidates", {"render_id": "r:5", "marks": [1, 3]},
     {"candidates": ["ps:1/c:1", "ps:1/c:3"], "n_active": 500}, ["prev:2"], "ok"),
    ("select.from_candidates", {"handles": ["ps:1/c:7"]}, {"n_active": 50}, ["prev:5"], "ok"),
    ("select.grow", {"seeds": ["prev:1"], "max_radius_m": 0.5, "negative": ["sel:2"]}, {"n_active": 10}, ["prev:3"],
     "ok"),
    ("select.combine", {"op": "union", "a": "obj:1", "b": "prev:2"}, {"n_active": 2500}, ["prev:4"], "ok"),
    ("select.combine", {"op": "subtract", "a": "prev:2", "b": "sel:2"}, {}, [], "empty"),
    ("select.region", {"render_id": "r:5", "box": [10, 10, 85, 84], "snap": "candidates"},
     {"n_active": 900, "fallback": False, "candidates": ["ps:1/c:1"], "n_not_visible_in_last_render": 30},
     ["prev:6"], "ok"),
    ("select.region", {"render_id": "r:5", "polygon": [[1, 1], [9, 1], [9, 9]]}, {"n_active": 40}, ["prev:7"], "ok"),
    ("select.region", {"render_id": "r:5", "box": [1, 1, 2, 2]}, {}, [], "empty"),
    ("measure.distance", {"a": "obj:1", "b": "prev:2", "definition": "nearest"}, {"distance_m": 0.4}, [], "ok"),
    ("measure.box", {"handle": "prev:1"}, {"size_m": [1, 0.5, 0.7], "centroid": [1, 2, 0.4]}, [], "ok"),
    ("measure.height", {"handle": "obj:1"}, {"height_m": 0.7, "bottom_m": 0.02, "top_m": 0.72}, [], "ok"),
    ("relation.query", {"a": "prev:1", "b": "obj:2", "predicate": "left_of", "frame": "ego"},
     {"holds": True, "margin_m": 0.2}, [], "ok"),
    ("edit.transform", {"handle": "obj:1", "translate": [0.5, 0, 0], "rotate_z_deg": 90}, {"n_moved": 2391}, [],
     "ok"),
    ("edit.delete", {"handle": "prev:2"}, {"n_deleted": 500}, [], "ok"),
    ("edit.undo", {}, {"reverted": "points.delete", "scene_rev": 3}, [], "ok"),
    ("answer.final", {"answer": "the board", "confidence": 0.7, "limitations": "none",
                      "grounding": [{"handle": "prev:1", "role": "target"}, {"handle": "obj:2", "role": "reference"},
                                    {"handle": "sel:3", "role": "anchor"}]}, {}, [], "ok"),
    ("answer.final", {"answer": "x", "abstain": True, "limitations": "not visible"}, {}, [], "ok"),
    ("initial view", None, {"first_view": {"tiles": [{"tile": 1, "given_visible_px": 83},
                                                      {"tile": 2, "given_visible_px": 0},
                                                      {"tile": 3, "given_visible_px": 12}, {"tile": 4}]},
                            "given": {"handle": "obj:1", "n_points": 493}}, [], "ok"),
    ("initial view", None, {}, [], "ok"),
    ("unsolicited observation", None, {}, [], "ok"),
]
#: Garbles seen in reviews and their kin: doubled articles, placeholder words, a dropped handle leaving
#: "as target as reference", "the point a new point".
BAD = [re.compile(p, re.I) for p in (r"\b(a|an|the)\s+(a|an|the)\b", r"\ba new point\b", r"\bas (the )?\w+ as\b",
                                      r"\bNone\b", r"\?", r"\ban action an action\b", r"\bpoint a chosen\b",
                                      r"\(\s*\)", r"\s[,.;:]", r"  ", r"\bnan\b", r"\bthe image the image\b",
                                      r"\b(\w+) \1\b")]


@pytest.mark.parametrize("case", CASES, ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_every_template_reads_cleanly_in_both_variants(case):
    tool, args, result, created, status = case
    key = "o:0" if tool == "initial view" else "a:3"
    card = StepCard(key=key, actor="script" if tool == "initial view" else "agent", tool=tool, args=args,
                    status=status, result=result, created=list(created))
    verbose = narrate.describe_card(card, INFO)
    plain = narrate.plain_card(card, INFO)
    assert plain and verbose and not verbose.startswith("Ran "), verbose
    for text in (verbose.replace("(?)", ""), plain):
        for pat in BAD:
            assert not pat.search(text), (pat.pattern, text)
    assert plain.isascii()
    assert not narrate.HANDLE_RE.search(plain) and "{" not in plain


def test_every_registered_tool_is_covered_by_the_cases():
    assert {c[0] for c in CASES} >= set(narrate.TEMPLATES)


def test_specific_garbles_are_gone():
    focus = StepCard(key="a:1", tool="view.preset", args={"preset": "front", "focus": [1, 2, 0.5]}, status="ok")
    assert narrate.plain_card(focus) == "Looked at a chosen point from the front."
    ans = StepCard(key="a:2", tool="answer.final", status="ok",
                   args={"answer": "x", "grounding": [{"handle": "prev:1", "role": "target"},
                                                      {"handle": "prev:2", "role": "reference"}]})
    p = narrate.plain_card(ans)
    assert "a preview as the target and a preview as the reference" in p, p
    long = "a " * 100 + "chair"
    full = StepCard(key="a:3", tool="answer.final", status="ok", args={"answer": long})
    assert narrate.describe_card(full).endswith("...”.")  # the timeline line stays short; replay.html has it all


# ------------------------------------------------------------------------------------------------ given object
def test_given_outline_is_narrated():
    assert narrate.given_view_note({"given_visible_px": 1234}) == \
        " The given object was in view, outlined in cyan (1,234 px)."
    assert narrate.given_view_note({"given_visible_px": 0}) == " The given object was not in view."
    assert "without the cyan outline" in narrate.given_view_note({"given_mark": False, "given_visible_px": 0})
    assert narrate.given_view_note({}) == ""                 # runs without a given object say nothing
    o0 = StepCard(key="o:0", actor="script", tool="initial view", status="ok",
                  result={"first_view": {"tiles": [{"tile": 1, "given_visible_px": 9}, {"tile": 2,
                                                                                          "given_visible_px": 0}]},
                          "given": {"handle": "obj:1", "n_points": 493}})
    s = narrate.plain_card(o0)
    assert "a 2-view overview" in s and "object to describe (493 points), outlined in cyan" in s
    assert s.endswith("it is in view in tile 1.")
    orbit = StepCard(key="a:1", tool="view.orbit", args={"d_yaw_deg": 90}, status="ok",
                     result={"given_visible_px": 0})
    assert narrate.plain_card(orbit).endswith("The given object was not in view.")


def test_given_object_is_cyan_in_the_human_view_legend():
    from pcharness.gui.viz import GIVEN_LEGEND, GIVEN_RGB8, SELECTION_COLORS, legend_rows, scene_colours
    from pcharness.scene import SceneStore, fixtures

    st = SceneStore(fixtures.make("boxes3"), seed=0).state
    ids = np.arange(100, 200, dtype=np.int64)
    members = [("sel:1", "seed", np.arange(0, 50)), ("obj:1", "given: the object to describe", ids)]
    pid, col, legend = scene_colours(st, True, members=members)          # found by its "given: " name
    assert dict((h, c) for h, _, c in legend) == {"sel:1": SELECTION_COLORS[0], "obj:1": GIVEN_RGB8}
    rows = legend_rows(legend)
    assert rows[1][0] == f"obj:1 'given: the object to describe' = {GIVEN_LEGEND}" and rows[1][1] == GIVEN_RGB8
    pos = {int(p): i for i, p in enumerate(pid)}
    _, raw, _ = scene_colours(st, False, members=members)
    j = pos[150]                                          # a given point: blended toward the agent views' cyan
    want = np.round(raw[j] * 0.4 + np.asarray(GIVEN_RGB8) * 0.6)
    assert np.abs(col[j].astype(int) - want).max() <= 1
    _, col2, legend2 = scene_colours(st, True, members=members, given="sel:1")
    assert legend2[0][2] == GIVEN_RGB8 and legend2[1][2] == SELECTION_COLORS[0]


def test_model_learns_given_ego_and_not_shown(run_dir):
    m = WorkspaceModel(run_dir, question="Q?", ego={"position": [1, 2, 0], "yaw_deg": 30})
    assert m.question_text == "Q?" and m.ego["yaw_deg"] == 30
    ev = [
        {"seq": 0, "t": 0, "run_id": "r", "type": "run_started", "action_id": None,
         "payload": {"run_id": "r", "scene_id": "s", "track": "T1", "edit": False, "scene_rev": 0, "task": "prompt"}},
        {"seq": 1, "t": 0, "run_id": "r", "type": "observation", "action_id": None,
         "payload": {"observation_id": "o:0", "status": "ok", "result": {
             "given": {"handle": "obj:1", "label": "the object to describe", "n_points": 493, "note": "n"}}}},
        {"seq": 2, "t": 0, "run_id": "r", "type": "action_proposed", "action_id": "a:1",
         "payload": {"actor": "agent", "tool": "view.ego", "raw": {"tool": "view.ego", "args": {}},
                     "batch_id": "b:1", "batch_index": 1, "batch_len": 2}},
        {"seq": 3, "t": 0, "run_id": "r", "type": "action_proposed", "action_id": "a:2",
         "payload": {"actor": "agent", "tool": "view.orbit", "raw": {"tool": "view.orbit", "args": {}},
                     "batch_id": "b:1", "batch_index": 2, "batch_len": 2}},
        {"seq": 4, "t": 0, "run_id": "r", "type": "observation", "action_id": "a:2",
         "payload": {"observation_id": "o:1", "status": "ok", "result": {}, "batch": [
             {"action_id": "a:1", "tool": "view.ego", "status": "ok", "result": {"ego": {
                 "pose": {"position": [1, 2, 0], "yaw_deg": 30}, "eye": [1, 2, 1.55]}, "given_visible_px": 4}},
             {"action_id": "a:2", "tool": "view.orbit", "status": "ok", "result": {}, "not_shown": ["r:9"]}]}},
    ]
    m.apply_all(ev)
    assert m.chat[0].text == "Q?"                           # an old pack's chat shows the (backfilled) question
    assert m.given == {"handle": "obj:1", "label": "the object to describe", "n_points": 493}
    assert m.ego["eye"] == [1, 2, 1.55] and m.not_shown == {"r:9"}
    assert m.cards["a:2"].not_shown == ["r:9"]
    s = narrate.plain_card(m.cards["a:2"])
    assert "its image was not shown to the agent" in s
    assert "outlined in cyan (4 px)" in narrate.describe_card(m.cards["a:1"])
    m.renders["r:9"] = {"record": {"render_id": "r:9", "scene_rev": 0}, "paths": {"clean": "renders/x.png"}}
    from pcharness.gui.viewmodel import AgentViewMode

    av = AgentViewMode(selected="r:9")
    assert "NOT SHOWN TO THE AGENT" in av.target(m)["banner"]


# ------------------------------------------------------------------------------------------------ observer
def test_observer_marker_geometry():
    from pcharness.gui.viz import observer_marker

    mk = observer_marker([1.0, 2.0, 0.97], 90.0, 1.55, floor_z=-0.05, size=0.4, exact=True)
    assert mk.eye == (1.0, 2.0, 1.55) and mk.floor == (1.0, 2.0, -0.05) and mk.exact
    assert np.allclose(mk.direction, (0, 1, 0)) and np.allclose(mk.apex, (1.0, 2.4, 1.55))
    seg = mk.segments()
    assert seg.shape == (2, 2, 3) and np.allclose(seg[0, 1], mk.eye)


def test_observer_mesh_points_along_the_yaw():
    pytest.importorskip("open3d")
    from pcharness.gui.viz import observer_marker, observer_mesh

    for yaw in (0.0, -18.58, 174.8, 180.0, -90.0):
        mk = observer_marker([0.5, -1.0, 0.0], yaw, 1.6, size=0.35)
        v = np.asarray(observer_mesh(mk).vertices)
        tip = v[np.argmax(v @ np.asarray(mk.direction))]
        assert np.allclose(tip, mk.apex, atol=1e-6), (yaw, tip, mk.apex)


def test_ego_eye_height_matches_view_ego():
    from pcharness.gui.viz import ego_eye_z
    from pcharness.scene import SceneStore, fixtures

    st = SceneStore(fixtures.make("table_chairs"), seed=0).state
    eye, floor = ego_eye_z(st, 1.0, 1.0)
    assert abs(eye - floor - 1.6) < 1e-9 and abs(floor) < 0.1   # the fixture's floor is z = 0


@pytest.mark.skipif(not egl_available(), reason="no headless EGL for Open3D OffscreenRenderer here")
def test_replay_draws_the_observer_and_the_given_cyan(run_dir):
    from gui_helpers import agent_episode, real_engine, shared_offscreen
    from test_gui_app import _fake_gui, _get

    from pcharness.gui import app as app_mod
    from pcharness.gui.controller import GuiConfig
    from pcharness.gui.viz import OBSERVER_GEOMETRY, OBSERVER_LEGEND
    from pcharness.scene import SceneStore, fixtures

    agent_episode(run_dir, real_engine("boxes3"), ['answer.final {"answer":"x","grounding":[],"confidence":0.1,'
                                                   '"limitations":"t","abstain":true}'])
    man = json.loads((run_dir / "run.json").read_text())
    man["config"]["ego_pose"] = {"position": [0.5, 0.5, 0.0], "yaw_deg": 45.0}
    (run_dir / "run.json").write_text(json.dumps(man))
    g, window = _fake_gui()
    off = shared_offscreen()
    app = app_mod.GuiApp(GuiConfig(scene="auto"), str(run_dir), gui=g, post=lambda fn: fn(), scene=off.scene,
                         store=SceneStore(fixtures.make("boxes3"), seed=0), clock=lambda: 100.0)
    app._observer_sync = True
    app._update_agent_layer(force=True)
    assert off.scene.has_geometry(OBSERVER_GEOMETRY) and app.observer is not None and not app.observer.exact
    assert abs(app.observer.eye[2] - app.observer.floor[2] - 1.6) < 1e-9
    assert any(r[0] == OBSERVER_LEGEND for r in app._legend_shown)
    app._toggle_flag("observer", False)
    assert not off.scene.has_geometry(OBSERVER_GEOMETRY) and not any(r[0] == OBSERVER_LEGEND
                                                                     for r in app._legend_shown)
    assert "observer" in app.chk and _get(app.chk["observer"], "text") == "observer"


# ------------------------------------------------------------------------------------------------ pack depth
def test_mask3d_pack_root_follows_pack_json(tmp_path):
    from pcharness.segment.mask3d_runs import pack_root_of

    deep = tmp_path / "pack" / "exp" / "scanrefer" / "bench-refer-1"
    deep.mkdir(parents=True)
    assert pack_root_of(deep) == (tmp_path / "pack" / "exp").resolve()        # no pack.json: two levels up
    (tmp_path / "pack" / "pack.json").write_text("{}")
    assert pack_root_of(deep) == (tmp_path / "pack").resolve()                 # benchmark pack: three levels up


def test_find_run_masks_of_a_proposal_file_run(tmp_path):
    from pcharness.segment import mask3d_runs as M
    from pcharness.segment.mask3d_bundle import BUNDLE_CHECKPOINT

    rd = tmp_path / "run"
    rd.mkdir()
    (rd / "run.json").write_text(json.dumps({"config": {"proposal_mask3d": "masks", "mask3d": {
        "checkpoint_id": BUNDLE_CHECKPOINT, "geometry_fingerprint": "f" * 64, "content_sha256": "x"}}}))
    masks, why = M.find_run_masks(rd)
    assert masks is None and "proposal file" in why        # a reason, never a crash


# ------------------------------------------------------------------------------------------------ printer, chat question, replay paths
def test_printer_shows_the_dataset_question():
    from pcharness.cli.printer import EventPrinter

    ev = Event(seq=0, t=0.0, run_id="r", type="run_started", action_id=None,
               payload={"run_id": "r", "scene_id": "scannet_neutral:scene-0000000001", "track": "T1", "edit": False, "scene_rev": 0,
                        "task": "FORMAT RULES ...", "question": ABS_Q})
    line = EventPrinter(None).format(ev)
    assert "\n" not in line and "question=The black adjustable" in line and "D. (-1.67, -0.52, 0.63)" in line


def test_truth_bridge_gets_absolute_paths(monkeypatch, tmp_path):
    from pcharness.gui import truth

    seen = []
    monkeypatch.setattr(truth, "_bridge", lambda args, timeout: seen.append(args) or {
        "task_id": "t", "family": "count", "answer": 3})
    monkeypatch.chdir(tmp_path)
    truth.load_truth("tasks.jsonl", "t", "priv", run_dir="pack/exp/run")
    truth.load_verdict("tasks.jsonl", "t", "priv", "pack/exp/run")
    for args in seen:
        paths = [args[i + 1] for i, a in enumerate(args) if a in ("--task-file", "--private", "--run")]
        assert paths and all(Path(p).is_absolute() and p.startswith(str(tmp_path.resolve())) for p in paths)


def test_replay_model_root_is_absolute(run_dir, monkeypatch):
    from gui_helpers import agent_episode, real_engine

    from pcharness.gui.viewmodel import ReplayModel

    agent_episode(run_dir, real_engine("boxes3"), ['answer.final {"answer":"x","grounding":[],"confidence":0.1,'
                                                   '"limitations":"t"}'])
    monkeypatch.chdir(run_dir.parent)
    rm = ReplayModel(run_dir.name)
    assert rm.root.is_absolute() and rm.model.run_root == rm.root


# ------------------------------------------------------------------------------------------------ first view, hygiene
def test_front_end_first_view_defaults(tmp_path):
    from pcharness.cli.session import resolve_first_view

    assert resolve_first_view(None) == "composite_a"
    assert resolve_first_view("default") == "default"
    rd = tmp_path / "old"
    rd.mkdir()
    (rd / "run.json").write_text(json.dumps({"config": {}}))
    assert resolve_first_view(None, f"replay:{rd}") == "default"           # an old trace replays unchanged
    (rd / "run.json").write_text(json.dumps({"config": {"first_view": "composite_b"}}))
    assert resolve_first_view(None, f"replay:{rd}") == "composite_b"
    assert resolve_first_view("composite_a", f"replay:{rd}") == "composite_a"
    with pytest.raises(ValueError):
        resolve_first_view("nope")


def test_gui_engine_factory_and_parser_use_the_front_end_default(monkeypatch):
    from pcharness.cli.main import build_parser
    from pcharness.gui import controller as C

    seen = {}

    def fake_build(scene, **kw):
        seen.update(kw)

        class S:
            engine = "E"
        return S()
    import pcharness.cli.session as session

    monkeypatch.setattr(session, "build_engine", fake_build)
    assert C.default_engine_factory(C.GuiConfig(scene="synthetic:boxes3"), "agent", None, None) == "E"
    assert seen["first_view"] == "composite_a"
    assert C.default_engine_factory(C.GuiConfig(scene="x", first_view="default"), "manual", None, None) == "E"
    assert seen["first_view"] == "default"
    p = build_parser()
    for cmd in ("run", "chat", "gui"):
        a = p.parse_args([cmd, "--scene", "fake"])
        assert a.first_view is None                       # resolved later (replay keeps the recorded one)


def test_replay_budget_honours_recorded_attempts(tmp_path):
    from pcharness.cli.session import replay_budget

    rd = tmp_path / "run"
    rd.mkdir()
    evs = [{"seq": i, "type": "llm_response", "payload": {"status": "success", "attempts": a}}
           for i, a in enumerate([1, 3, 1, 2])]
    (rd / "events.jsonl").write_text("\n".join(json.dumps(e) for e in evs) + "\n")
    (rd / "run.json").write_text(json.dumps({"contracts_version": "contracts/0.11",
                                             "config": {"max_requests": 10, "max_images": 12}}))
    assert replay_budget(f"replay:{rd}") == {"max_requests": 7, "max_images": 12}   # 3 retries were charged then
    (rd / "run.json").write_text(json.dumps({"contracts_version": "contracts/0.12",
                                             "config": {"max_requests": 10, "max_images": 12}}))
    assert replay_budget(f"replay:{rd}") == {"max_requests": 10, "max_images": 12}  # retries not charged
    assert replay_budget("mock:x") == {} and replay_budget(None) == {}


def test_session_controller_close_joins_its_worker():
    from pcharness.gui.controller import GuiConfig, MainThreadQueue, SessionController

    ctl = SessionController(GuiConfig(scene="fake"), MainThreadQueue())
    assert ctl.close() is True                            # never started
    ctl2 = SessionController(GuiConfig(scene="fake"), MainThreadQueue())
    gate = threading.Event()
    ctl2._submit("job", gate.wait)
    w = ctl2._worker
    assert w is not None and w.is_alive()
    gate.set()
    assert ctl2.close(timeout=5.0) is True and not w.is_alive()
