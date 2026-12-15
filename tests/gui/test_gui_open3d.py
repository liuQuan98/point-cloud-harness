"""Tests on real Open3D rendering, headless (EGL ``OffscreenRenderer``; skipped when EGL is unavailable):

- locked-3D camera parameters set on a real Open3D camera read back equal to the render record's;
- leaving the agent view restores the human camera exactly;
- locked-3D fidelity: the GUI's locked-3D settings rendered by Filament vs the agent's stored PNG (MAD <= 3/255);
- isolation: with every GUI visualisation drawn, agent renders are byte-identical to a run without them.

The ``OffscreenRenderer``'s ``Open3DScene`` stands in for ``SceneWidget.scene`` (same class, same Filament engine).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from gui_helpers import REPO, Clock, egl_available, shared_offscreen

from pcharness.contracts import Camera

pytestmark = pytest.mark.skipif(not egl_available(), reason="no headless EGL for Open3D OffscreenRenderer here")

FIDELITY_MAX = 3.0  # /255, acceptance


def offscreen():
    """The shared OffscreenRenderer (see ``gui_helpers.shared_offscreen``)."""
    return shared_offscreen()


def _episode(run_dir: Path, fixture: str, lines: list[str], edit: bool = False, hook=None):
    from pcharness.agent import Agent, ImageRetention, PromptConfig, ScriptPolicy
    from pcharness.agent.backends import run_budget
    from pcharness.llm import MockLLM
    from pcharness.render import Renderer
    from pcharness.runtime import AutoApprove, Engine
    from pcharness.scene import SceneStore, fixtures
    from pcharness.tools import ToolRegistry

    eng = Engine(SceneStore(fixtures.make(fixture), seed=0), Renderer(), ToolRegistry.default("T1", edit), run_dir,
                 track="T1", edit=edit, approval_policy=AutoApprove(), run_id="o3d", clock=Clock())
    agent = Agent(eng, MockLLM(ScriptPolicy(lines), budget=run_budget(12, 16), max_attempts=1), PromptConfig(),
                  ImageRetention())
    if hook is not None:
        hook(eng)  # before o:0 (subscribers see the whole run)
    agent.start("styling probe", 12, max_images=16)
    while True:
        if hook is not None:
            hook(eng)
        if not agent.step():
            break
    if hook is not None:
        hook(eng)
    return eng


LINES = ['view.orbit {"d_yaw_deg":40}', 'candidate.propose {"scale":"coarse"}',
         'candidate.inspect {"handles":["ps:1/c:1"]}', 'view.preset {"preset":"front"}',
         'select.show {"handles":["ps:1/c:2"]}', 'view.set {"eye":[-2,-3,2.5],"target":[0.5,0.5,0.4],"fov_v_deg":45}',
         'view.preset {"preset":"top","projection":"ortho"}',
         'answer.final {"answer":"x","grounding":[],"confidence":0.1,"limitations":"probe","abstain":true}']


def test_locked3d_camera_on_real_open3d_equals_record(run_dir):
    from pcharness.gui.hints import camera_from_o3d
    from pcharness.gui.locked3d import apply_camera, locked3d_params
    from pcharness.render import cameras

    eng = _episode(run_dir, "boxes3", LINES)
    r = offscreen()
    checked = set()
    for h, e in sorted(eng.renders.items()):
        cam = e.record.camera
        p = locked3d_params(e.record)
        apply_camera(r.scene.camera, p)
        c = r.scene.camera
        assert c.get_near() == pytest.approx(cam.near) and c.get_far() == pytest.approx(cam.far)
        d = float(np.linalg.norm(np.subtract(cam.target, cam.eye)))
        back = camera_from_o3d(np.asarray(c.get_model_matrix()), np.asarray(c.get_projection_matrix()), 640, 478,
                               c.get_near(), c.get_far(), d)
        assert back.projection == cam.projection
        assert np.allclose(back.eye, cam.eye, atol=1e-5) and np.allclose(back.target, cam.target, atol=1e-4)
        _, up, _ = cameras.view_basis(cam)
        assert np.allclose(back.up, up, atol=1e-5)
        if cam.projection == "perspective":
            assert back.fov_v_deg == pytest.approx(cam.fov_v_deg, abs=1e-4)
            assert c.get_field_of_view() == pytest.approx(cam.fov_v_deg, abs=1e-4)
        else:
            assert back.ortho_height_m == pytest.approx(cam.ortho_height_m, rel=1e-5)
        P = np.asarray(c.get_projection_matrix())
        assert P[1, 1] / P[0, 0] == pytest.approx(640 / 478, rel=1e-5)  # forced 640:478 aspect
        checked.add(cam.projection)
    assert checked == {"ortho", "perspective"}
    eng.close()


@pytest.mark.parametrize("projection", ["perspective", "ortho"])
def test_leaving_agent_view_restores_human_camera_exactly(projection):
    import open3d.visualization.rendering as R

    from pcharness.gui.app import restore_camera
    from pcharness.gui.locked3d import apply_camera, locked3d_params

    r = offscreen()
    c = r.scene.camera
    if projection == "perspective":
        c.set_projection(37.0, 1.6, 0.02, 500.0, R.Camera.FovType.Vertical)
    else:
        c.set_projection(R.Camera.Projection.Ortho, -3.0, 3.0, -1.5, 1.5, 0.1, 90.0)
    c.look_at([1.0, 2.0, 0.0], [5.0, -3.0, 4.0], [0.0, 0.0, 1.0])
    M0, P0 = np.asarray(c.get_model_matrix()).copy(), np.asarray(c.get_projection_matrix()).copy()
    saved = (M0, P0, c.get_near(), c.get_far(), 800, 500)
    agent = Camera("perspective", (0.0, -4.0, 2.0), (0.0, 0.0, 0.5), (0.0, 0.0, 1.0), 60.0, None)
    from pcharness.contracts import RenderRecord

    apply_camera(c, locked3d_params(RenderRecord(None, 0, agent, 2.0, (0.55, 0.55, 0.55), "rgb")))
    assert not np.allclose(np.asarray(c.get_model_matrix()), M0)
    restore_camera(c, saved)
    assert np.allclose(np.asarray(c.get_model_matrix()), M0, atol=1e-5)
    assert np.allclose(np.asarray(c.get_projection_matrix()), P0, atol=1e-5)


def _variant(rec) -> str:
    return next(k for k in ("clean", "highlight", "after", "before") if k in rec.variants)


def _fidelity(run_dir: Path, fixture: str) -> list[dict]:
    from PIL import Image

    from pcharness.gui.locked3d import MembershipResolver, cutaway_keep, locked3d_params, show_locked3d

    eng = _episode(run_dir, fixture, LINES)
    st = eng.store.state
    resolve = MembershipResolver.from_engine(eng)
    r = offscreen()
    out = []
    for h, e in sorted(eng.renders.items()):
        p = locked3d_params(e.record)
        show_locked3d(r.scene, st, p, resolve, cutaway_keep(st, p))
        img = np.asarray(r.render_to_image())[..., :3].astype(np.int64)
        ref = np.asarray(Image.open(run_dir / e.record.variants[_variant(e.record)]).convert("RGB")).astype(np.int64)
        assert img.shape == ref.shape == (478, 640, 3)
        d = np.abs(img - ref)
        corner = np.ones(d.shape[:2], dtype=bool)
        corner[-60:, :60] = False   # axis glyph (bottom-left)
        corner[-44:, -220:] = False  # scale bar (bottom-right, ortho)
        out.append({"fixture": fixture, "render": str(h), "projection": e.record.camera.projection,
                    "variant": _variant(e.record), "point_size_px": e.record.point_size_px,
                    "highlight": [str(x) for x in e.record.highlight], "cutaway": e.record.cutaway is not None,
                    "mad": float(d.mean()), "mad_without_corner_annotations": float(d[corner].mean()),
                    "frac_px_diff_gt10": float((d.max(axis=2) > 10).mean())})
    eng.close()
    return out


@pytest.mark.parametrize("fixture", ["table_chairs", "boxes3"])
def test_locked3d_fidelity(run_dir, fixture):
    rows = _fidelity(run_dir, fixture)
    assert len(rows) >= 8 and {r["projection"] for r in rows} == {"ortho", "perspective"}
    assert any(r["highlight"] for r in rows) and any(r["cutaway"] for r in rows)
    worst = max(r["mad"] for r in rows)
    mean = float(np.mean([r["mad"] for r in rows]))
    report = REPO / "outputs" / "gui_fidelity" / f"fidelity_{fixture}.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({"worst_mad": worst, "mean_mad": mean, "renders": rows}, indent=1))
    print(f"\nlocked-3D fidelity {fixture}: worst MAD {worst:.3f}/255, mean {mean:.3f}/255 over {len(rows)} renders")
    assert worst <= FIDELITY_MAX, rows


def _digest(run_dir: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((run_dir / "renders").iterdir())}


def test_isolation_visualisations_never_reach_agent_renders(run_dir):
    """Twin runs of one MockLLM script on the real stack: run B draws every GUI visualisation (glyph, frustum,
    dash, crop box, trail, selection highlights + legend, hint snapshot, exact image, locked 3D) into a GUI scene
    between steps; every agent render file and render record is byte-identical to run A's, and the engine's
    renderer was called the same number of times."""
    from pcharness.gui import viz
    from pcharness.gui.hints import pick_hint, snapshot_human_view
    from pcharness.gui.locked3d import MembershipResolver, cutaway_keep, locked3d_params, show_locked3d
    from pcharness.gui.viewmodel import AgentViewMode, WorkspaceModel
    from pcharness.render import cameras

    lines = LINES[:2] + ['select.save {"source":"ps:1/c:1","name":"c1"}', 'select.show {"handles":["sel:1"]}',
                         'edit.transform {"handle":"sel:1","translate":[0.2,0,0]}'] + LINES[3:]

    def counting(eng):
        orig = eng.renderer.render
        eng.renderer.calls = 0

        def render(*a, **k):
            eng.renderer.calls += 1
            return orig(*a, **k)
        eng.renderer.render = render

    calls = {}

    def hook_a(eng):
        if not hasattr(eng.renderer, "calls"):
            counting(eng)
        calls["a"] = eng.renderer.calls

    model = WorkspaceModel()
    r = offscreen()
    layer = viz.AgentLayer()
    flags = viz.VizFlags(glyph=True, frustum=True, crop=True, trail=True, highlight=True)

    def hook_b(eng):
        if not hasattr(eng.renderer, "calls"):
            counting(eng)
            model.run_root = Path(eng.run_dir)
            eng.bus.subscribe(model.apply, lossless=True)
            return
        n0 = eng.renderer.calls
        st = eng.store.state
        sc = r.scene
        viz.show_scene(sc, st, True)
        view = model.agent_view or {}
        human = cameras.preset(st, "oblique", width=900, height=600)
        layer.update(sc, camera=view.get("camera"), crop=view.get("crop"), label="agent", trail=viz.trail_pairs(model),
                     flags=flags, scene_diag=5.0, view_cam=human)
        snap = snapshot_human_view(st, human)
        ys, xs = np.nonzero(snap.ids >= 0)
        if len(xs):
            pick_hint(snap, (int(xs[0]), int(ys[0])), st)
        av = AgentViewMode()
        av.enter("human", "exact")
        t = av.target(model)
        if t is not None:
            assert t["image_path"].exists()
            p = locked3d_params(t["record"])
            show_locked3d(sc, st, p, MembershipResolver.from_engine(eng), cutaway_keep(st, p))
            r.render_to_image()
        av.leave()
        assert eng.renderer.calls == n0  # nothing the GUI drew went through the engine's renderer
        calls["b"] = eng.renderer.calls

    a = _episode(run_dir / "a", "table_chairs", lines, edit=True, hook=hook_a)
    b = _episode(run_dir / "b", "table_chairs", lines, edit=True, hook=hook_b)
    try:
        da, db = _digest(run_dir / "a"), _digest(run_dir / "b")
        assert da == db and len(da) >= 20
        def recs(d):
            return [json.loads(x)["payload"]["record"] for x in (d / "events.jsonl").read_text().splitlines()
                    if '"type":"render"' in x]
        assert recs(run_dir / "a") == recs(run_dir / "b")
        assert calls["a"] == calls["b"] > 0
        assert len(layer.names) > 5 and model.trail  # the visualisations really were drawn
        assert a.view.to_dict() == b.view.to_dict()
    finally:
        a.close()
        b.close()
