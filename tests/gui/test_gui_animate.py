"""The agent glyph animator (fake clock): duration, ease profile, path on the spline segment, exact
endpoints, slerped orientation, speed doubling while behind, reset after draining, no skipped pose."""

from __future__ import annotations

import numpy as np
import pytest

from pcharness.contracts import Camera
from pcharness.gui import spline
from pcharness.gui.animate import GlyphAnimator, mat_to_quat, quat_to_mat, slerp, smootherstep, smootherstep_velocity
from pcharness.render import cameras


def cam(eye, target, up=(0.0, 0.0, 1.0), proj="perspective", fov=60.0, oh=None):
    return Camera(proj, tuple(map(float, eye)), tuple(map(float, target)), tuple(map(float, up)),
                  fov if proj == "perspective" else None, oh if proj == "ortho" else None).to_dict()


def _arc_fraction(poly: np.ndarray, x) -> tuple[float, float]:
    """(arc-length fraction along the polyline of its closest point to ``x``, distance to it)."""
    x = np.asarray(x, dtype=np.float64)
    seg = np.diff(poly, axis=0)
    lens = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    best = (np.inf, 0.0)
    for i, (a, d, ln) in enumerate(zip(poly[:-1], seg, lens)):
        f = 0.0 if ln == 0 else float(np.clip(np.dot(x - a, d) / ln ** 2, 0.0, 1.0))
        dist = float(np.linalg.norm(a + f * d - x))
        if dist < best[0] - 1e-12:
            best = (dist, (cum[i] + f * ln) / cum[-1])
    return best[1], best[0]


P = [cam((0, -4, 2), (0, 0, 0.5)), cam((3, -3, 2), (0, 0, 0.5)), cam((4, 1, 2.5), (1, 0, 0.5)),
     cam((1, 4, 3), (0, 0, 0)), cam((-3, 2, 2), (0, 0, 1))]


def test_smootherstep_profile():
    u = np.linspace(0, 1, 101)
    s = smootherstep(u)
    assert s[0] == 0 and s[-1] == 1 and np.all(np.diff(s) > 0)
    assert smootherstep_velocity(0.0) == 0 and smootherstep_velocity(1.0) == 0
    assert smootherstep(0.5) == pytest.approx(0.5)


def test_one_segment_one_second_ease_and_exact_ends():
    a = GlyphAnimator()
    a.push(P[0], 10.0)
    first = a.sample(10.0)
    assert first.pose == P[0] and first.queue_len == 0      # the first pose shows at once
    a.push(P[1], 10.0)
    assert a.sample(10.0).pose == P[0]                      # s = 0: exactly the start pose
    progress = []
    for t in np.linspace(10.0, 11.0, 41)[1:-1]:
        smp = a.sample(t)
        assert smp.queue_len == 1 and smp.speed == 1 and smp.segment == 0
        progress.append(smp.progress)
        assert smp.progress == pytest.approx(float(smootherstep(t - 10.0)), abs=1e-9)
    assert np.all(np.diff(progress) > 0)
    end = a.sample(11.0)
    assert end.pose == P[1] and end.queue_len == 0          # done after exactly 1 s; final pose exact
    # zero velocity at both ends (finite differences of the eased progress)
    b = GlyphAnimator()
    b.push(P[0], 0.0)
    b.push(P[1], 0.0)
    eps = 1e-4
    assert b.sample(eps).progress / eps < 1e-6
    b.sample(1.0 - eps)
    near_end = b.sample(1.0 - eps).progress
    assert (1.0 - near_end) / eps < 1e-6


def test_position_on_spline_segment_and_orientation_slerp():
    a = GlyphAnimator()
    for i, p in enumerate(P[:3]):
        a.push(p, 0.0 if i == 0 else 100.0)  # P1 queued at 100, P2 queued (busy) at 100 -> speed 2
    eyes, dirs = spline.camera_path_inputs(P[:3])
    drawn = spline.sample_path(eyes, dirs)          # exactly what the viewer draws
    seg0 = drawn.xyz[: spline.SAMPLES_PER_SEGMENT + 1]
    for t in np.linspace(100.0, 100.5, 11)[1:-1]:
        smp = a.sample(t)
        assert smp.segment == 0
        # on the drawn polyline of segment 0, at arc fraction = eased progress
        frac, dist = _arc_fraction(seg0, smp.pose["eye"])
        assert dist < 1e-9 and frac == pytest.approx(smp.progress, abs=1e-9)
        # orientation: unit frame, between the end orientations (slerp of the camera frame)
        r, u, f = cameras.view_basis(Camera.from_dict(smp.pose))
        q0 = mat_to_quat(np.column_stack(cameras.view_basis(Camera.from_dict(P[0]))[:2] +
                                         (-np.asarray(cameras.view_basis(Camera.from_dict(P[0]))[2]),)))
        q1 = mat_to_quat(np.column_stack(cameras.view_basis(Camera.from_dict(P[1]))[:2] +
                                         (-np.asarray(cameras.view_basis(Camera.from_dict(P[1]))[2]),)))
        q = slerp(q0, q1, smp.progress)
        assert np.allclose(quat_to_mat(q)[:, 2], -np.asarray(f), atol=1e-6)
        assert np.allclose(quat_to_mat(q)[:, 1], np.asarray(u), atol=1e-6)
    assert a.sample(100.5).pose == P[1]        # end of segment 0 at speed 2: exactly P1, no skip
    assert a.sample(101.0).pose == P[2]


def test_pure_rotation_keeps_position():
    a = GlyphAnimator()
    a.push(cam((0, -4, 2), (0, 0, 0)), 0.0)
    a.push(cam((0, -4, 2), (2, 0, 0)), 0.0)
    smp = a.sample(0.5)
    assert np.allclose(smp.pose["eye"], [0, -4, 2]) and smp.queue_len == 1


def test_duplicate_push_ignored():
    a = GlyphAnimator()
    a.push(P[0], 0.0)
    assert a.push(P[1], 0.0) and not a.push(dict(P[1]), 0.1)
    assert a.queue_len == 1 and a.speed == 1


def test_speed_doubling_queue_and_reset_after_draining():
    a = GlyphAnimator()
    a.push(P[0], -5.0)                       # at rest at P0
    speeds = []
    reached: list[dict] = []
    for t, p in zip((0.0, 0.4, 0.6, 0.7), P[1:]):
        a.push(p, t)
        speeds.append(a.speed)
    assert speeds == [1.0, 2.0, 4.0, 8.0]
    assert a.sample(0.7).queue_len >= 2
    # step the clock finely: every segment plays, in order (no pose skipped)
    t = 0.7
    segs: list[int] = []
    while t < 3.0:
        t += 0.001
        smp = a.sample(t)
        if smp.segment is not None and (not segs or segs[-1] != smp.segment):
            segs.append(smp.segment)
        if smp.queue_len == 0:
            break
    assert segs == [0, 1, 2, 3] or segs == [1, 2, 3]   # segment 0 may already be at 0.7 + 1 ms
    assert a.queue_len == 0 and a.speed == 1.0   # drained: speed back to normal
    assert a.sample(t).pose == P[4]              # final pose exact
    assert t < 1.1                               # 4 segments caught up in ~1.05 s instead of 4 s
    # segment timing: P1 at 1 s speed 1 for 0.4 s (u=0.4), then speed 2 until 0.6 (u=0.8), speed 4 -> ends 0.65,
    # P2 at speed 4 from 0.65 -> 0.7 (u=0.2), then speed 8: remaining 0.8/8 = 0.1 -> 0.8; P3 0.8..0.925; P4 ..1.05?
    # (speed 8: 0.125 s per segment) -> drained at 1.05
    b = GlyphAnimator()
    b.push(P[0], -5.0)
    for tt, p in zip((0.0, 0.4, 0.6), P[1:]):
        b.push(p, tt)
    assert b.sample(0.649).segment == 0 and b.sample(0.651).segment == 1
    b.push(P[4], 0.7)
    assert b.speed == 8.0
    assert b.sample(0.799).segment == 1 and b.sample(0.801).segment == 2
    assert b.sample(0.924).segment == 2 and b.sample(0.926).segment == 3
    assert b.sample(1.049).queue_len == 1 and b.sample(1.051).queue_len == 0 and b.speed == 1.0
    # the next pose after draining plays at normal speed again
    b.push(P[0], 2.0)
    assert b.speed == 1.0 and b.sample(2.5).queue_len == 1 and b.sample(3.0).pose == P[0]


def test_reset_jumps_to_rest():
    a = GlyphAnimator()
    a.push(P[0], 0.0)
    a.push(P[1], 0.0)
    a.reset(P[:3], 0.1)
    smp = a.sample(0.1)
    assert smp.pose == P[2] and smp.queue_len == 0 and smp.speed == 1.0
    a.reset()
    assert a.sample(0.2).pose is None


@pytest.mark.parametrize("case", ["oblique", "opposing_loop"])
def test_uniform_speed_along_drawn_curve(case):
    """Distance travelled along the drawn polyline is proportional to smootherstep(t / T), also for a
    segment whose Hermite parameterisation is strongly non-uniform (a loop: the start view opposes the motion)."""
    if case == "oblique":
        p0, p1 = P[0], P[1]
    else:  # moving +x while the first camera looks -x and the second looks +y: the segment loops back first
        p0, p1 = cam((0, 0, 1), (-2, 0, 1)), cam((2, 0, 1), (2, 3, 1))
    a = GlyphAnimator()
    a.push(p0, 0.0)
    a.push(p1, 0.0)
    eyes, dirs = spline.camera_path_inputs([p0, p1])
    poly = spline.sample_path(eyes, dirs).xyz
    path = spline.hermite_bezier(eyes, dirs)
    assert a.sample(0.0).pose == p0                                   # exact start pose
    hermite_dev = 0.0
    for t in np.linspace(0.0, 1.0, 81)[1:-1]:
        smp = a.sample(t)
        frac, dist = _arc_fraction(poly, smp.pose["eye"])
        assert dist < 1e-9                                            # on the drawn polyline
        assert frac == pytest.approx(float(smootherstep(t)), abs=1e-6)  # uniform speed x ease
        hermite_dev = max(hermite_dev, abs(_arc_fraction(poly, path.evaluate(0, float(smootherstep(t))))[0]
                                           - float(smootherstep(t))))
    if case == "opposing_loop":
        assert hermite_dev > 0.05      # the old u-parameterised motion would have been visibly non-uniform here
    end = a.sample(1.0)
    assert end.pose == p1 and end.queue_len == 0                      # exact endpoint


def test_uniform_speed_endpoints_exact_and_speedup_rule_kept():
    a = GlyphAnimator()
    a.push(P[0], 0.0)
    a.push(P[1], 0.0)
    assert a.sample(0.0).pose == P[0]
    a.push(P[2], 0.5)                       # pushed while busy: speed 2 from t = 0.5 (rest of segment 0 in 0.25 s)
    assert a.speed == 2.0
    assert a.sample(0.7499).segment == 0 and a.sample(0.7501).segment == 1
    assert a.sample(1.25).pose == P[2] and a.speed == 1.0      # drained: exact pose, speed reset
