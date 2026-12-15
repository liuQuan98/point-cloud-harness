"""GUI replay rebuilds the run's initial scene from the dataset scene and ``run.json`` ``scene.initial_transform``,
and warns when the fingerprint does not reproduce. Stand-in gui widgets, the shared offscreen Open3D scene, scripted
mock-LLM runs on the real stack; no network."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from gui_helpers import REPO, egl_available, scripted_run, shared_offscreen

SCRIPT = ['view.orbit {"d_yaw_deg":30}',
          'answer.final {"answer":"about 1.2 m","grounding":[],"confidence":0.4,"limitations":"by eye"}']
#: A rigid change of the dataset scene: 30 degrees about z, then a shift.
RIGID = [[0.8660254037844387, -0.5, 0.0, 1.0], [0.5, 0.8660254037844387, 0.0, -2.0], [0.0, 0.0, 1.0, 0.0],
         [0.0, 0.0, 0.0, 1.0]]
NOTE = "the scene was edited point by point (move_distractor); this initial state cannot be rebuilt"


@pytest.fixture(scope="module")
def runs():
    """``{"clean", "rigid", "edited"}`` run dirs on boxes3: the dataset scene as loaded, a rigid transform of it
    (recorded as ``initial_transform`` + fingerprint), and a non-rigid edit (``initial_transform: null`` + note)."""
    from pcharness.scene import fixtures
    from pcharness.scene.transform import IDENTITY, apply_transform, fingerprint_of, to_list

    d = REPO / "outputs" / "pytest" / "gui_replay_scene"
    if d.exists():
        shutil.rmtree(d)
    base = fixtures.make("boxes3")
    rigid = apply_transform(base, np.asarray(RIGID))
    moved = np.array(base.xyz, dtype=np.float64)
    moved[:100] += 0.5
    import dataclasses

    edited = dataclasses.replace(base, xyz=moved)
    out = {
        "clean": scripted_run(d / "clean", SCRIPT, scene_info={"initial_transform": [list(r) for r in IDENTITY]}),
        "rigid": scripted_run(d / "rigid", SCRIPT, scene=rigid,
                              scene_info={"initial_transform": to_list(np.asarray(RIGID)),
                                          "initial_transform_fingerprint": fingerprint_of(rigid)}),
        "edited": scripted_run(d / "edited", SCRIPT, scene=edited,
                               scene_info={"initial_transform": None, "initial_state_note": NOTE}),
    }
    return out


def _app(run, monkeypatch, loads=None):
    """A replay GuiApp of ``run`` (no store injected: the app loads it) with a counting scene loader."""
    from test_gui_app import _fake_gui

    import pcharness.cli.session as session
    from pcharness.gui import app as app_mod
    from pcharness.gui.controller import GuiConfig, MainThreadQueue
    from pcharness.scene import SceneStore, fixtures

    calls = loads if loads is not None else []

    def loader(scene, voxel_m=None):
        calls.append(scene)
        assert scene == "synthetic:boxes3"
        return SceneStore(fixtures.make("boxes3"), seed=0)
    monkeypatch.setattr(session, "load_store", loader)
    g, _ = _fake_gui()
    q = MainThreadQueue()
    off = shared_offscreen()
    return app_mod.GuiApp(GuiConfig(scene="auto"), str(run), gui=g, post=q, scene=off.scene), q


def _started_fp(rd: Path) -> str:
    for line in (rd / "events.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e["type"] == "run_started":
            return e["payload"]["geometry_fingerprint"]
    raise AssertionError


@pytest.mark.skipif(not egl_available(), reason="no headless EGL for Open3D OffscreenRenderer here")
def test_replay_rebuilds_the_rigid_scene(runs, monkeypatch):
    rigid = runs["rigid"]
    loads: list[str] = []
    app, q = _app(rigid, monkeypatch, loads)
    man = json.loads((rigid / "run.json").read_text())
    assert loads == ["synthetic:boxes3"] and app.scene_warning is None
    fp = app.store.state.geometry_fingerprint
    assert fp == man["scene"]["initial_transform_fingerprint"] == _started_fp(rigid)
    from pcharness.scene import fixtures
    from pcharness.scene.transform import fingerprint_of

    assert fp != fingerprint_of(fixtures.make("boxes3"))  # the transform was applied
    assert "WARNING" not in app.lbl_task.text
    assert not app.chk_gt.visible                         # no benchmark experiment around this run


@pytest.mark.skipif(not egl_available(), reason="no headless EGL for Open3D OffscreenRenderer here")
def test_replay_warns_when_the_scene_does_not_reproduce(runs, monkeypatch, run_dir):
    # clean run: identity, no warning
    app, _ = _app(runs["clean"], monkeypatch)
    assert app.scene_warning is None and app.store.state.geometry_fingerprint == _started_fp(runs["clean"])
    # non-rigid edit: initial_transform null -> warning with the note, shown in the header and the status
    app, _ = _app(runs["edited"], monkeypatch)
    assert "may not line up" in app.scene_warning and "move_distractor" in app.scene_warning
    assert "WARNING: scene geometry differs" in app.lbl_task.text and app.status == app.scene_warning
    # a rigid run recorded without the field, and one with a wrong matrix
    old = run_dir / "old"
    shutil.copytree(runs["rigid"], old)
    m = json.loads((old / "run.json").read_text())
    good = m["scene"].pop("initial_transform")
    m["scene"].pop("initial_transform_fingerprint")
    (old / "run.json").write_text(json.dumps(m))
    app, _ = _app(old, monkeypatch)
    assert "recorded without initial_transform" in app.scene_warning
    wrong = run_dir / "wrong"
    shutil.copytree(runs["rigid"], wrong)
    m = json.loads((wrong / "run.json").read_text())
    m["scene"]["initial_transform"] = [[1, 0, 0, 0.5], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    (wrong / "run.json").write_text(json.dumps(m))
    app, _ = _app(wrong, monkeypatch)
    assert app.scene_warning.startswith("scene geometry differs from the recorded run")
    assert good != m["scene"]["initial_transform"]
