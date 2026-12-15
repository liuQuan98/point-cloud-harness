"""Agent-camera geometry (headless, numeric): frustum corners through ``cameras.project`` land on the
image corners within 0.5 px (perspective and ortho), glyph pose = eye/target/up, glyph sizing, trail picking."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from pcharness.contracts import Box, Camera
from pcharness.gui import agent_camera as ac
from pcharness.render import cameras


def _cams() -> list[Camera]:
    out = [
        Camera("perspective", (4.0, -1.0, 3.0), (1.0, 2.0, 0.5), (0.0, 0.0, 1.0), 60.0, None),
        Camera("perspective", (0.1, 0.2, 9.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 20.0, None, 640, 478, 0.05, 50.0),
        Camera("perspective", (-3.0, -3.0, 2.0), (0.5, 0.5, 0.7), (0.3, 0.1, 1.0), 90.0, None),
        Camera("ortho", (6.09, 11.15, 4.17), (6.09, 11.15, 1.57), (0.0, 1.0, 0.0), None, 8.086),
        Camera("ortho", (0.0, -5.0, 1.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0), None, 2.5, 640, 478, 0.05, 30.0),
        Camera("ortho", (2.0, 3.0, 4.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), None, 0.3),
    ]
    rng = np.random.default_rng(0)
    for i in range(20):
        eye = rng.uniform(-10, 10, 3)
        tgt = eye + rng.normal(size=3) * rng.uniform(0.5, 8)
        if i % 2:
            out.append(Camera("perspective", tuple(eye), tuple(tgt), (0.0, 0.0, 1.0), float(rng.uniform(20, 90)), None))
        else:
            out.append(Camera("ortho", tuple(eye), tuple(tgt), (0.0, 0.0, 1.0), None, float(rng.uniform(0.2, 50))))
    return out


@pytest.mark.parametrize("cam", _cams(), ids=lambda c: f"{c.projection}-{c.eye[0]:.2f}")
def test_frustum_corners_project_to_image_corners(cam):
    want = ac.image_corners(cam)
    for depth in (cam.near, ac.display_depth(cam), 0.5 * (cam.near + cam.far), cam.far):
        uv, d, _ = cameras.project(cam, ac.frustum_corners(cam, depth))
        assert np.abs(uv - want).max() <= 0.5, (depth, uv)
        assert np.allclose(d, depth, atol=1e-6 * max(1.0, depth))
    f = ac.frustum(cam)
    if cam.projection == "perspective":
        # every point along each eye->corner ray projects onto that corner
        for k in range(4):
            for t in (0.3, 0.7, 1.0):
                p = f.eye + t * (f.corners[k] - f.eye)
                uv, _, _ = cameras.project(cam, p[None])
                assert np.abs(uv[0] - want[k]).max() <= 0.5
        assert len(f.segments) == 8
        assert np.allclose(f.segments[:4, 0], f.eye)
    else:
        # ortho: parallel edges along forward from the near face to the far face
        _, _, fwd = cameras.view_basis(cam)
        edges = f.segments[8:]
        dirs = edges[:, 1] - edges[:, 0]
        assert np.allclose(np.cross(dirs, fwd), 0, atol=1e-9)
        assert len(f.segments) == 12
    # the dash runs from the eye to the target (its last dash ends half a period short of the target)
    assert np.allclose(f.dash[0, 0], cam.eye)
    gap = np.linalg.norm(f.dash[-1, 1] - np.asarray(cam.target))
    assert gap == pytest.approx(np.linalg.norm(np.subtract(cam.target, cam.eye)) / 24)


def test_exact_aspect_640_478():
    cam = Camera("perspective", (0.0, -5.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 60.0, None)
    c = ac.frustum_corners(cam, 5.0)
    w = np.linalg.norm(c[1] - c[0])
    h = np.linalg.norm(c[3] - c[0])
    assert w / h == pytest.approx(640 / 478, rel=1e-12)
    assert h == pytest.approx(2 * 5.0 * math.tan(math.radians(30)), rel=1e-12)
    o = Camera("ortho", (0.0, -5.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), None, 3.0)
    c = ac.frustum_corners(o)
    assert np.linalg.norm(c[3] - c[0]) == pytest.approx(3.0) and np.linalg.norm(c[1] - c[0]) == pytest.approx(
        3.0 * 640 / 478)


def test_recorded_run_cameras(run_dir):
    """Cameras from real render events (generated on the real stack): corner check on every one."""
    from gui_helpers import agent_episode, real_engine

    final = ('answer.final {"answer":"x","grounding":[],"confidence":0.1,"limitations":"t",'
             '"abstain":true}')
    agent_episode(run_dir, real_engine("table_chairs"), ['view.orbit {"d_yaw_deg":70,"d_pitch_deg":10}',
                                                          'view.preset {"preset":"left"}', final])
    cams = [Camera.from_dict(json.loads(x)["payload"]["record"]["camera"])
            for x in (run_dir / "events.jsonl").read_text().splitlines() if '"type":"render"' in x]
    assert {c.projection for c in cams} == {"ortho", "perspective"} and len(cams) >= 4
    for cam in cams:
        uv, _, _ = cameras.project(cam, ac.frustum_corners(cam))
        assert np.abs(uv - ac.image_corners(cam)).max() <= 0.5


@pytest.mark.parametrize("cam", _cams()[:6], ids=lambda c: c.projection)
def test_glyph_pose_equals_eye_target_up(cam):
    p = ac.glyph_pose(cam)
    assert tuple(p.eye) == tuple(cam.eye) and tuple(p.target) == tuple(cam.target)
    fwd = np.subtract(cam.target, cam.eye)
    assert np.allclose(p.forward, fwd / np.linalg.norm(fwd))
    up = np.asarray(cam.up) - np.dot(cam.up, p.forward) * p.forward
    assert np.allclose(p.up, up / np.linalg.norm(up))  # the camera's up, orthogonalised
    assert np.allclose(np.cross(p.forward, p.up), p.right)
    g = ac.glyph(cam, 0.3)
    assert np.allclose(g.cone_apex, cam.eye)
    rim = g.cone_base.mean(axis=0)
    assert np.allclose((rim - p.eye) / np.linalg.norm(rim - p.eye), p.forward)  # lens points at the target
    tick = g.up_tick[1] - g.up_tick[0]
    assert np.allclose(tick / np.linalg.norm(tick), p.up) and np.linalg.norm(tick) == pytest.approx(0.18)
    body_c = g.body.mean(axis=0)
    assert np.dot(body_c - p.eye, p.forward) < 0  # body behind the eye
    assert g.segments().shape[1:] == (2, 3)


def test_glyph_size_fraction_and_min_pixels():
    diag = 10.0
    assert ac.glyph_size(diag, (0, 0, 0)) == pytest.approx(0.3)
    near = Camera("perspective", (0.0, -2.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 60.0, None, 800, 600)
    far = Camera("perspective", (0.0, -500.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 60.0, None, 800, 600, 0.05, 1e4)
    assert ac.glyph_size(diag, (0, 0, 0), near) == pytest.approx(0.3)
    s = ac.glyph_size(diag, (0, 0, 0), far)
    px = s / ac.world_per_pixel(far, (0, 0, 0))
    assert s > 0.3 and px == pytest.approx(ac.GLYPH_MIN_PX)
    ortho = Camera("ortho", (0.0, 0.0, 10.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), None, 600.0, 800, 600)
    assert ac.glyph_size(diag, (0, 0, 0), ortho) == pytest.approx(ac.GLYPH_MIN_PX)  # 1 m per pixel


def test_box_segments_and_dash():
    segs = ac.box_segments(Box((0, 0, 0), (1, 2, 3)))
    assert segs.shape == (12, 2, 3)
    lengths = sorted(np.round(np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1), 9))
    assert lengths == [1.0] * 4 + [2.0] * 4 + [3.0] * 4
    assert np.allclose(ac.box_segments({"min": [0, 0, 0], "max": [1, 2, 3]}), segs)
    d = ac.dashed_segments((0, 0, 0), (12, 0, 0), 12, 0.5)
    assert d.shape == (12, 2, 3) and np.allclose(d[:, 1, 0] - d[:, 0, 0], 0.5)


def test_pick_trail():
    view = Camera("perspective", (0.0, -10.0, 2.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 60.0, None, 800, 600)
    eyes = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, -20.0, 0.0)]  # the last is behind the camera
    uv, _, _ = cameras.project(view, np.asarray(eyes[:2], dtype=float))
    assert ac.pick_trail(view, uv[1] + 3, eyes) == 1
    assert ac.pick_trail(view, uv[0], eyes) == 0
    assert ac.pick_trail(view, (5.0, 5.0), eyes) is None
    assert ac.pick_trail(view, (400.0, 300.0), []) is None
    # ties go to the more recent glyph
    assert ac.pick_trail(view, uv[0], [eyes[0], eyes[0]]) == 1
