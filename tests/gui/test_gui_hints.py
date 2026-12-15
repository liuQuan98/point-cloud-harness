"""Click-to-hint: human camera <-> Open3D matrices, exact pick against the human-view snapshot, hint bound to
the snapshot revision and rejected after a geometry edit; the hint never touches the engine's renderer."""

from __future__ import annotations

import numpy as np
import pytest

from pcharness.contracts import Camera, Command
from pcharness.gui.hints import (StaleHintError, bind_hint, camera_from_o3d, map_click, o3d_matrices, pick_hint,
                                 snapshot_human_view)
from pcharness.render import cameras
from pcharness.scene import SceneStore, fixtures


@pytest.mark.parametrize("cam", [
    Camera("perspective", (4.0, -1.0, 3.0), (1.0, 2.0, 0.5), (0.0, 0.0, 1.0), 47.0, None, 1024, 700, 0.1, 80.0),
    Camera("ortho", (0.0, 0.0, 9.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), None, 6.5, 640, 478, 0.05, 200.0),
])
def test_camera_matrix_round_trip(cam):
    M, P = o3d_matrices(cam)
    d = float(np.linalg.norm(np.subtract(cam.target, cam.eye)))
    back = camera_from_o3d(M, P, cam.width, cam.height, cam.near, cam.far, d)
    assert back.projection == cam.projection
    assert np.allclose(back.eye, cam.eye) and np.allclose(back.target, cam.target)
    _, up, _ = cameras.view_basis(cam)
    assert np.allclose(back.up, up)
    if cam.projection == "perspective":
        assert back.fov_v_deg == pytest.approx(cam.fov_v_deg)
    else:
        assert back.ortho_height_m == pytest.approx(cam.ortho_height_m)
    pts = np.random.default_rng(0).uniform(-2, 2, (50, 3))
    assert np.allclose(cameras.project(back, pts)[0], cameras.project(cam, pts)[0])


def test_map_click():
    assert map_click((0, 0), (640, 478), (640, 478)) == (0, 0)
    assert map_click((639.9, 477.9), (640, 478), (640, 478)) == (639, 477)
    assert map_click((640, 10), (640, 478), (640, 478)) is None
    assert map_click((100, 50), (1280, 956), (640, 478)) == (50, 25)


def _store():
    return SceneStore(fixtures.make("table_chairs"), seed=0)


def test_pick_hint_exact_and_view_record():
    store = _store()
    st = store.state
    cam = cameras.preset(st, "oblique", width=900, height=700)
    snap = snapshot_human_view(st, cam)
    assert snap.ids.shape == (700, 900) and snap.scene_rev == 0 and snap.record.render_id is None
    ys, xs = np.nonzero(snap.ids >= 0)
    for k in (0, len(xs) // 3, len(xs) - 1):
        px = (int(xs[k]), int(ys[k]))
        h = pick_hint(snap, px, st, radius_px=0)
        assert h.pick.status == "exact" and int(h.point_ids[0]) == int(snap.ids[px[1], px[0]])
        assert np.allclose(h.xyz, st.xyz[h.point_ids[0]])
        assert h.view_record["scene_rev"] == 0 and h.view_record["camera"] == cam.to_dict()
        assert h.view_record["pixel"] == list(px) and "point" in h.describe()
    bg = np.argwhere(snap.ids < 0)[0]
    assert pick_hint(snap, (int(bg[1]), int(bg[0])), st, radius_px=0) is None
    hint = bind_hint(pick_hint(snap, (int(xs[0]), int(ys[0])), st), st)
    assert hint.point_ids.tolist() == [int(snap.ids[ys[0], xs[0]])]


def test_hint_rejected_after_geometry_edit_not_after_membership_change():
    store = _store()
    st0 = store.state
    snap = snapshot_human_view(st0, cameras.preset(st0, "top", width=640, height=478))
    ys, xs = np.nonzero(snap.ids >= 0)
    pending = pick_hint(snap, (int(xs[0]), int(ys[0])), st0)
    ids = [int(i) for i in np.flatnonzero(st0.active)[:50]]
    # a membership commit (selection.create) does not change scene_rev: the hint stays valid
    res = store.commit(Command.create("c1", "selection.create", {"kind": "sel", "ids": ids, "name": "s",
                                                                 "provenance": {"tool": "gui-test"}}, 0))
    assert res.ok and store.state.rev == 0
    assert bind_hint(pending, store.state).point_ids.size == 1
    # a geometry edit does: the pending hint is rejected
    res = store.commit(Command.create("c2", "points.delete", {"handle": str(res.created[0])}, 0))
    assert res.ok and store.state.rev == 1
    with pytest.raises(StaleHintError, match="scene_rev 0.*scene_rev 1"):
        bind_hint(pending, store.state)
    with pytest.raises(StaleHintError):  # and picking on the old snapshot is stale too
        pick_hint(snap, (int(xs[0]), int(ys[0])), store.state)


def test_hint_uses_a_gui_renderer_never_the_engine_one(run_dir):
    """The snapshot renders with its own CPU renderer: the engine's renderer is not called."""
    from gui_helpers import Clock

    from pcharness.render import Renderer
    from pcharness.runtime import Engine
    from pcharness.tools import ToolRegistry

    class Counting(Renderer):
        calls = 0

        def render(self, *a, **k):
            Counting.calls += 1
            return super().render(*a, **k)

    eng = Engine(_store(), Counting(), ToolRegistry.default("T1", False), run_dir, run_id="h", clock=Clock())
    eng.initial_observation("x")
    n = Counting.calls
    st = eng.store.state
    snap = snapshot_human_view(st, cameras.preset(st, "front", width=320, height=240))
    ys, xs = np.nonzero(snap.ids >= 0)
    eng.inject_human("here", bind_hint(pick_hint(snap, (int(xs[0]), int(ys[0])), st), st))
    assert Counting.calls == n
    obs = eng.unsolicited_observation()
    hi = obs.human_input[0]["hint"]
    assert hi["n_points"] == 1 and hi["view_record"]["source"] == "human_view" and hi["view_record"]["scene_rev"] == 0
    eng.close()
