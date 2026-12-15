"""The agent camera path curve (C1 Hermite with view-direction tangents) and its viridis colours."""

from __future__ import annotations

import numpy as np
import pytest

from pcharness.gui import spline as sp


def _unit(v):
    return v / np.linalg.norm(v)


def _seg_dist(x, a, b):
    """Distance from points x[N,3] to the segment a-b."""
    ab = b - a
    t = np.clip(((x - a) @ ab) / max(float(ab @ ab), 1e-300), 0.0, 1.0)
    return np.linalg.norm(x - (a + t[:, None] * ab), axis=1)


def _angle(u, v):
    c = float(np.dot(_unit(u), _unit(v)))
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def _random_case(seed, n=9):
    rng = np.random.default_rng(seed)
    p = np.cumsum(rng.normal(size=(n, 3)) * rng.uniform(0.05, 3.0, size=(n, 1)), axis=0)
    d = rng.normal(size=(n, 3))
    return p, d


def _zigzag(n=10, short=0.1, long=3.0):
    pts = [np.zeros(3)]
    for i in range(1, n):
        step = long if i % 2 else short
        pts.append(pts[-1] + np.array([step, (-1) ** i * step, 0.3 * (-1) ** (i // 2)]))
    return np.asarray(pts)


@pytest.mark.parametrize("seed", range(6))
def test_interpolates_every_position_and_tangent_is_view_direction(seed):
    p, d = _random_case(seed)
    path = sp.hermite_bezier(p, d)
    assert path.n_segments == len(p) - 1
    for i in range(path.n_segments):
        assert np.linalg.norm(path.evaluate(i, 0.0) - p[i]) <= 1e-9
        assert np.linalg.norm(path.evaluate(i, 1.0) - p[i + 1]) <= 1e-9
    for i in range(len(p)):
        tans = ([path.derivative(i, 0.0)] if i < path.n_segments else []) + \
               ([path.derivative(i - 1, 1.0)] if i > 0 else [])
        for t in tans:
            assert np.dot(t, d[i]) > 0 and _angle(t, d[i]) <= 1e-6


@pytest.mark.parametrize("seed", range(6))
def test_c1_equal_derivative_vectors_at_joints(seed):
    p, d = _random_case(seed)
    path = sp.hermite_bezier(p, d)
    for i in range(path.n_segments - 1):
        a, b = path.derivative(i, 1.0), path.derivative(i + 1, 0.0)
        assert np.linalg.norm(a - b) <= 1e-9 * max(1.0, np.linalg.norm(a))


def _max_rel_deviation(p, d, scale=sp.TANGENT_SCALE):
    path = sp.hermite_bezier(p, d, scale)
    worst = 0.0
    u = np.linspace(0, 1, 401)
    for i in range(path.n_segments):
        a, b = path.points[i], path.points[i + 1]
        dev = _seg_dist(path.evaluate(i, u), a, b).max()
        assert dev <= path.deviation_bound(i) * (1 + 1e-9) + 1e-12
        worst = max(worst, dev / np.linalg.norm(b - a))
    return worst


def test_bounded_deviation_adversarial():
    """Guaranteed bound C/4 of the chord (C = 0.75 -> 0.1875), whatever the view directions: zig-zags with forward,
    backward (view opposing motion) and perpendicular directions, and random directions."""
    bound = sp.TANGENT_SCALE / 4
    p = _zigzag()
    chords = np.diff(p, axis=0)
    fwd = np.vstack([chords, chords[-1:]])
    worst = {}
    worst["forward"] = _max_rel_deviation(p, fwd)
    worst["opposing"] = _max_rel_deviation(p, -fwd)
    perp = np.cross(fwd, [0.0, 0.0, 1.0])
    perp[1::2] *= -1          # alternate: consecutive directions oppose each other, perpendicular to the chords
    worst["perpendicular_alternating"] = _max_rel_deviation(p, perp)
    rng = np.random.default_rng(7)
    worst["random"] = max(_max_rel_deviation(p, rng.normal(size=p.shape)) for _ in range(50))
    assert all(v <= bound + 1e-12 for v in worst.values()), worst
    # the bound is tight: opposing perpendicular directions at the two ends of a chord reach it at u = 1/2
    p2 = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    d2 = np.array([[0.0, 1, 0], [0.0, -1, 0]])
    assert _max_rel_deviation(p2, d2) == pytest.approx(bound, rel=1e-3)
    # a larger C deviates more (C = 1 -> 0.25): the deviation scales with C
    assert _max_rel_deviation(p2, d2, 1.0) == pytest.approx(0.25, rel=1e-3)


def test_edge_cases_one_two_collinear_duplicates_rotation():
    # none / one position: no segments; sampling gives that single point
    assert sp.hermite_bezier(np.zeros((0, 3)), np.zeros((0, 3))).n_segments == 0
    one = sp.sample_path([[1.0, 2.0, 3.0]], [[0.0, 0.0, -1.0]])
    assert one.xyz.shape == (1, 3) and one.lines.shape == (0, 2) and np.allclose(one.xyz[0], [1, 2, 3])
    # two positions with view along the chord: a straight segment
    two = sp.hermite_bezier([[0, 0, 0], [2, 0, 0]], [[1, 0, 0], [1, 0, 0]])
    pts = two.evaluate(0, np.linspace(0, 1, 11))
    assert np.allclose(pts[:, 1:], 0) and np.all(np.diff(pts[:, 0]) > 0)
    # collinear positions looking along the line stay on the line
    col = sp.sample_path([[0, 0, 0], [1, 1, 1], [3, 3, 3], [4, 4, 4]], [[1, 1, 1]] * 4)
    assert np.allclose(np.cross(col.xyz, [1, 1, 1]), 0, atol=1e-9)
    # duplicates and a pure rotation at one eye collapse to one control point with the latest direction
    p = [[0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0], [2, 1, 0]]
    d = [[1, 0, 0], [0, 1, 0], [0, -1, 0], [1, 1, 0], [1, 0, 0]]
    path = sp.hermite_bezier(p, d)
    assert len(path.points) == 3 and path.n_segments == 2
    assert np.allclose(path.directions[1], _unit(np.array([1.0, 1.0, 0.0])))
    assert np.all(np.isfinite(sp.sample_path(p, d).xyz))
    # a zero view direction (eye == target) falls back to the chord
    z = sp.hermite_bezier([[0, 0, 0], [1, 0, 0]], [[0, 0, 0], [0, 0, 0]])
    assert np.allclose(z.directions, [[1, 0, 0], [1, 0, 0]])
    with pytest.raises(ValueError):
        sp.hermite_bezier([[0, 0, 0]], [])


def test_colours_blue_green_yellow_and_fade_toward_white():
    p, d = _random_case(3, n=6)
    s = sp.sample_path(p, d, background=(1.0, 1.0, 1.0), fade_max=0.0)
    assert s.s[0] == 0.0 and s.s[-1] == 1.0 and np.all(np.diff(s.s) >= 0)
    old, mid, new = s.rgb[0], s.rgb[len(s.rgb) // 2], s.rgb[-1]
    assert old[2] > old[0] and old[2] > old[1]                 # blue
    assert mid[1] > mid[0] and mid[1] > mid[2]                 # green
    assert new[0] > 0.8 and new[1] > 0.8 and new[2] < 0.3      # yellow
    faded = sp.sample_path(p, d, background=(1.0, 1.0, 1.0))
    assert np.allclose(faded.rgb[-1], new)                     # "now" is not faded
    assert np.all(faded.rgb[0] > old) and faded.rgb[0][2] > faded.rgb[0][0]   # oldest paler, still bluish
    assert s.lines.shape == (len(s.xyz) - 1, 2)


def test_viridis_table_matches_matplotlib_if_available():
    pytest.importorskip("matplotlib")
    import matplotlib

    ref = matplotlib.colormaps["viridis"]
    for t in np.linspace(0, 1, 41):
        assert np.abs(sp.viridis(t) - np.asarray(ref(t)[:3])).max() < 0.025


def test_camera_path_inputs():
    eyes, dirs = sp.camera_path_inputs([{"eye": [0, 0, 1], "target": [1, 0, 1]}, {"eye": [1, 1, 1], "target": [1, 1, 0]}])
    assert eyes.shape == (2, 3) and np.allclose(dirs, [[1, 0, 0], [0, 0, -1]])
