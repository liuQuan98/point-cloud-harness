"""Locked-3D parameters and point styling (headless, no Open3D rendering): parameters equal the render record's,
crop/cutaway/isolated/highlight styling, mark anchors, run-dir vs engine membership resolution."""

from __future__ import annotations

import numpy as np
import pytest
from gui_helpers import Clock

from pcharness.contracts import Box, Camera, CutawaySpec, Handle, RenderRecord
from pcharness.gui.locked3d import (MembershipResolver, build_point_cloud, locked3d_params, mark_anchors,
                                    srgb_encode)
from pcharness.render import cameras
from pcharness.render.overlays import HIGHLIGHT_PALETTE, TINT_ALPHA


def _rec(cam: Camera, **kw) -> RenderRecord:
    base = dict(render_id=Handle("r", 4), scene_rev=2, camera=cam, point_size_px=3.0, background=(0.55, 0.55, 0.55),
                color_mode="rgb")
    base.update(kw)
    return RenderRecord(**base)


@pytest.mark.parametrize("cam", [
    Camera("perspective", (4.0, -1.0, 3.0), (1.0, 2.0, 0.5), (0.0, 0.0, 1.0), 47.0, None, 640, 478, 0.05, 80.0),
    Camera("ortho", (6.0, 11.0, 4.2), (6.0, 11.0, 1.5), (0.0, 1.0, 0.0), None, 8.086, 640, 478, 0.05, 200.0),
])
def test_locked3d_params_equal_record(cam):
    rec = _rec(cam, crop=Box((0, 0, 0), (1, 2, 3)), cutaway=CutawaySpec("auto", [], "n"),
               highlight=[Handle("sel", 1)], marks={1: Handle("ps", 1, "c", 3)}, color_mode="height")
    for src in (rec, rec.to_dict()):
        p = locked3d_params(src)
        assert p.projection == cam.projection and p.near == cam.near and p.far == cam.far
        assert p.eye == cam.eye and p.target == cam.target
        _, true_up, _ = cameras.view_basis(cam)
        assert np.allclose(p.up, true_up) and np.dot(p.up, cam.up) > 0
        assert (p.width, p.height) == (640, 478) and p.aspect == 640 / 478
        if cam.projection == "perspective":
            assert p.fov_v_deg == cam.fov_v_deg and p.ortho_half is None
        else:
            l, r, b, t = p.ortho_half
            assert t - b == pytest.approx(cam.ortho_height_m) and (r - l) / (t - b) == pytest.approx(640 / 478)
            assert l == -r and b == -t
        assert p.point_size_px == 3.0 and p.background == (0.55, 0.55, 0.55) and p.color_mode == "height"
        assert p.crop == rec.crop and p.cutaway == rec.cutaway and p.highlight == ("sel:1",)
        assert p.marks == {1: "ps:1/c:3"} and not p.isolated
        back = p.camera()
        pts = np.random.default_rng(1).uniform(-3, 3, (40, 3))
        assert np.allclose(cameras.project(back, pts)[0], cameras.project(cam, pts)[0])
    assert locked3d_params(_rec(cam, hidden_note="isolated: only ...")).isolated
    # the record flag decides; hidden_note is parsed only for old records without the key
    iso = _rec(cam, isolated=True)
    assert locked3d_params(iso).isolated and locked3d_params(iso.to_dict()).isolated
    old = _rec(cam, hidden_note="isolated: only ...").to_dict()
    assert locked3d_params(old).isolated is False  # the key is present (False): the note is not parsed
    old.pop("isolated")
    assert locked3d_params(old).isolated is True
    assert locked3d_params(rec).background_o3d[:3] == tuple(srgb_encode(0.55) for _ in range(3))
    assert srgb_encode(0.0) == 0.0 and srgb_encode(1.0) == pytest.approx(1.0)


def _state():
    from pcharness.scene import SceneStore, fixtures

    return SceneStore(fixtures.make("table_chairs"), seed=0).state


def test_build_point_cloud_crop_highlight_isolated():
    st = _state()
    cam = cameras.preset(st, "oblique")
    act = np.flatnonzero(st.active)
    lo, hi = st.xyz[act].min(axis=0), st.xyz[act].max(axis=0)
    crop = Box(tuple(lo), tuple((lo + hi) / 2))
    members = act[:300]
    resolve = lambda h: members if h == "sel:1" else None  # noqa: E731
    p = locked3d_params(_rec(cam, crop=crop, highlight=[Handle("sel", 1)], scene_rev=0))
    pid, xyz, col = build_point_cloud(st, p, resolve)
    inside = np.all((st.xyz[pid] >= crop.min) & (st.xyz[pid] <= crop.max), axis=1)
    assert inside.all() and np.allclose(xyz, st.xyz[pid])
    hm = np.isin(pid, members)
    raw = st.rgb[pid].astype(float)
    want_h = np.round(raw[hm] * (1 - TINT_ALPHA) + np.asarray(HIGHLIGHT_PALETTE[0]) * TINT_ALPHA)
    assert np.array_equal(col[hm], want_h.astype(np.uint8))
    lum = raw[~hm] @ np.array([0.299, 0.587, 0.114])
    want_o = np.round(0.55 * (0.5 * raw[~hm] + 0.5 * lum[:, None]) + 0.45 * 70.0)
    assert np.array_equal(col[~hm], want_o.astype(np.uint8))
    iso = locked3d_params(_rec(cam, highlight=[Handle("sel", 1)], hidden_note="isolated: x", scene_rev=0))
    pid2, _, _ = build_point_cloud(st, iso, resolve)
    assert set(pid2.tolist()) == set(members.tolist())
    keep = np.zeros(len(st.xyz), dtype=bool)
    keep[act[::2]] = True
    pid3, _, _ = build_point_cloud(st, locked3d_params(_rec(cam, scene_rev=0)), None, keep)
    assert set(pid3.tolist()) == set(act[::2].tolist())


def test_mark_anchor_on_candidate():
    st = _state()
    members = np.flatnonzero(st.active)[100:400]
    p = locked3d_params(_rec(cameras.preset(st, "top"), marks={2: Handle("ps", 1, "c", 5)}, scene_rev=0))
    a = mark_anchors(st, p, lambda h: members if h == "ps:1/c:5" else None)
    assert list(a) == [2] and any(np.allclose(a[2], st.xyz[i]) for i in members)


def test_membership_resolver_run_dir_matches_engine(run_dir):
    from pcharness.agent import Agent, ImageRetention, PromptConfig, ScriptPolicy
    from pcharness.agent.backends import run_budget
    from pcharness.llm import MockLLM
    from pcharness.render import Renderer
    from pcharness.runtime import Engine
    from pcharness.runtime.replay import RunReader
    from pcharness.scene import SceneStore, fixtures
    from pcharness.tools import ToolRegistry

    eng = Engine(SceneStore(fixtures.make("table_chairs"), seed=0), Renderer(), ToolRegistry.default("T1", False),
                 run_dir, run_id="res", clock=Clock())
    lines = ['candidate.propose {"scale":"coarse"}', 'select.save {"source":"ps:1/c:2","name":"c2"}',
             'answer.final {"answer":"x","grounding":[{"handle":"sel:1","role":"target"}],"confidence":0.2,'
             '"limitations":"t"}']
    Agent(eng, MockLLM(ScriptPolicy(lines), budget=run_budget(6, 12), max_attempts=1), PromptConfig(),
          ImageRetention()).run("t", 6)
    live = MembershipResolver.from_engine(eng)
    rep = MembershipResolver.from_run_dir(run_dir, list(RunReader(run_dir).events()))
    for h in ("ps:1/c:1", "ps:1/c:2", "sel:1"):
        a, b = live(h), rep(h)
        assert a is not None and np.array_equal(np.sort(a), np.sort(b)), h
    assert live("sel:9") is None and rep("ps:7/c:1") is None and rep("not a handle") is None
    eng.close()


# ------------------------------------------------------------------------------------------------ camera sync

class _FakeO3DCamera:
    """Records the camera state the way Open3D's ``rendering.Camera`` holds it (one projection, one pose)."""

    def __init__(self) -> None:
        self.proj: tuple = ("perspective", 60.0, 1.0, 0.1, 100.0)
        self.pose: tuple = ((0.0, 0.0, 0.0), (0.0, 0.0, 5.0), (0.0, 1.0, 0.0))   # look_at(center, eye, up)
        self.calls: list[str] = []
        self._fov = 60.0   # FilamentCamera keeps the last perspective fov; an ortho camera still reports it

    def set_projection(self, *a) -> None:
        import open3d.visualization.rendering as R

        if a[0] == R.Camera.Projection.Ortho:
            self.proj = ("ortho", *map(float, a[1:7]))
        else:
            assert a[4] == R.Camera.FovType.Vertical
            self.proj = ("perspective", *map(float, a[:4]))
            self._fov = float(a[0])
        self.calls.append("set_projection")

    def look_at(self, center, eye, up) -> None:
        self.pose = (tuple(map(float, center)), tuple(map(float, eye)), tuple(map(float, up)))
        self.calls.append("look_at")

    def get_field_of_view(self) -> float:
        return self._fov

    def get_near(self) -> float:
        return self.proj[-2]

    def get_far(self) -> float:
        return self.proj[-1]


class _FakeSceneWidget:
    """Emulates the Open3D 0.18 ``SceneWidget`` C++ behaviour that broke the locked view (SceneWidget.cpp):

    - ``setup_camera`` re-centres the pose on the bbox and sets the centre of rotation to its centre;
    - ``look_at`` also resets the projection (``UpdateFarPlane``: perspective, frame aspect, own near/far);
    - a frame size change makes the next ``draw`` reset the projection to ``perspective(GetFieldOfView(), frame
      aspect, near, far)`` - an ortho camera becomes perspective;
    - a mouse drag orbits about ``center_of_rotation``."""

    def __init__(self) -> None:
        self.scene = type("S", (), {})()
        self.scene.camera = _FakeO3DCamera()
        self.center_of_rotation = np.zeros(3, dtype=np.float32)
        self.frame = (1056, 960)
        self._frame_changed = False

    def setup_camera(self, fov, center) -> None:
        self.center_of_rotation = np.asarray(center, dtype=np.float32)
        self.scene.camera.set_projection(fov, self.frame[0] / self.frame[1], 0.1, 100.0, _vertical())
        self.scene.camera.look_at(center, np.add(center, (0, 0, 5)), (0, 1, 0))

    def look_at(self, center, eye, up) -> None:
        self.scene.camera.look_at(center, eye, up)
        self.center_of_rotation = np.asarray(center, dtype=np.float32)
        self.scene.camera.set_projection(self.scene.camera.get_field_of_view(), self.frame[0] / self.frame[1], 0.02,
                                         123.0, _vertical())

    def set_frame(self, w, h) -> None:
        if (w, h) != self.frame:
            self.frame = (w, h)
            self._frame_changed = True

    def draw(self) -> None:
        if self._frame_changed:
            self._frame_changed = False
            c = self.scene.camera
            c.set_projection(c.get_field_of_view(), self.frame[0] / self.frame[1], c.get_near(), c.get_far(),
                             _vertical())


def _vertical():
    import open3d.visualization.rendering as R

    return R.Camera.FovType.Vertical


def _expected(p) -> tuple:
    if p.projection == "ortho":
        return ("ortho", *p.ortho_half, p.near, p.far)
    return ("perspective", p.fov_v_deg, p.aspect, p.near, p.far)


CAMS = [Camera("perspective", (4.0, -1.0, 3.0), (1.0, 2.0, 0.5), (0.0, 0.0, 1.0), 47.0, None, 640, 478, 0.05, 80.0),
        Camera("ortho", (6.0, 11.0, 14.2), (6.0, 11.0, 1.5), (0.0, 1.0, 0.0), None, 8.086, 640, 478, 0.05, 200.0)]


@pytest.mark.parametrize("cam", CAMS, ids=["perspective", "ortho"])
@pytest.mark.parametrize("order", ["lock_before_layout", "lock_after_draw", "lock_between_layout_and_draw"])
def test_locked_camera_sequence_equals_record(cam, order):
    """Bug 1: whatever the order of the posted lock, the layout (frame shrinks to the fitted rectangle) and
    Open3D's draw, after the next tick the widget camera equals the record exactly and the centre of rotation is the
    record's target; window resizes later are re-corrected without touching the (possibly orbited) pose."""
    from pcharness.gui.app import letterbox
    from pcharness.gui.locked3d import LockedViewSync

    p = locked3d_params(_rec(cam))
    w = _FakeSceneWidget()
    w.setup_camera(60.0, (0.5, 0.5, 0.5))                 # the human view, orbiting about the bbox centre
    sync = LockedViewSync()
    _, _, fw, fh = letterbox((0, 0, 1056, 960))

    def layout():
        w.set_frame(fw, fh)
        sync.frame_set((fw, fh))

    if order == "lock_before_layout":
        sync.lock(w, p)
        sync.tick(w)
        layout()
        w.draw()
    elif order == "lock_after_draw":
        layout()
        w.draw()
        sync.lock(w, p)
    else:
        layout()
        sync.lock(w, p)
        w.draw()
    sync.tick(w)                                         # next loop pass: the tick re-applies the projection
    w.draw()
    c = w.scene.camera
    assert c.proj[0] == _expected(p)[0] and np.allclose(c.proj[1:], _expected(p)[1:])
    assert c.pose == (p.target, p.eye, p.up)
    assert np.allclose(w.center_of_rotation, p.target)
    # the user orbits (pose changes), then resizes the window: projection restored, orbited pose kept
    c.look_at(p.target, np.add(p.eye, (1.0, 0.0, 0.0)), p.up)
    orbited = c.pose
    fw, fh = fw - 100, fh - 75
    layout()
    w.draw()
    assert c.proj[0] == "perspective" and (cam.projection == "perspective" or c.proj != _expected(p))
    sync.tick(w)
    assert c.proj[0] == _expected(p)[0] and np.allclose(c.proj[1:], _expected(p)[1:]) and c.pose == orbited
    assert not sync.tick(w)                              # nothing pending: no further changes
    sync.release()
    layout()
    w.draw()
    assert not sync.tick(w)


def test_without_sync_the_old_sequence_was_wrong():
    """Documents the root cause: setting only ``scene.camera`` (the earlier GUI) left the centre of rotation at the
    human view's centre, and the frame change turned an ortho record into a perspective view."""
    from pcharness.gui.locked3d import apply_camera

    p = locked3d_params(_rec(CAMS[1]))
    w = _FakeSceneWidget()
    w.setup_camera(60.0, (0.5, 0.5, 0.5))
    apply_camera(w.scene.camera, p)
    w.set_frame(1056, 789)
    w.draw()
    assert w.scene.camera.proj[0] == "perspective"                     # the ortho view was lost
    assert not np.allclose(w.center_of_rotation, p.target)            # orbit about the wrong point
