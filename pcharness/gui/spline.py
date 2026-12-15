"""Agent camera path as a smooth 3D curve: a C1 cubic Hermite curve through every past agent camera
position whose tangent at each position points exactly along that render's viewing direction (eye -> target),
written as cubic Bezier segments, sampled densely and coloured along time with viridis.

Pure numpy, no Open3D and no matplotlib, so everything here is unit-tested headless;
:mod:`pcharness.gui.viz` turns the samples into an Open3D ``LineSet`` for the human viewer only.

Curve (world frame, metres). Inputs: positions ``P_i`` (camera eyes, time order) and unit view directions ``d_i``
(``normalize(target - eye)`` of the same camera record).

- **Duplicates.** Consecutive positions closer than :data:`DUP_EPS_M` (a pure rotation at one eye, or a render that
  kept the camera, e.g. ``select.show``) collapse into one control point. It keeps the **latest** view direction at
  that eye (the orientation the camera left with). A zero view direction (eye == target) falls back to the
  adjacent chord direction.
- **Tangent magnitudes.** ``m_i = C * min(|P_i - P_{i-1}|, |P_{i+1} - P_i|)``; the two ends use their single
  adjacent chord. ``C`` = :data:`TANGENT_SCALE` (0.75).
- **Segments.** Segment ``i`` is the cubic Bezier ``P_i, P_i + (m_i / 3) d_i, P_{i+1} - (m_{i+1} / 3) d_{i+1},
  P_{i+1}`` with local parameter ``u`` in [0, 1]. It interpolates both ends exactly. Its derivative is
  ``m_i d_i`` at ``u = 0`` and ``m_{i+1} d_{i+1}`` at ``u = 1``. So at every ``P_i`` the tangent is parallel to
  ``d_i`` with a positive dot product, and the two segments meeting there have **equal derivative vectors (C1)**,
  because ``m_i`` is shared.
- **Deviation bound (guaranteed).** Write the inner control points as ``P_i + e_1`` and ``P_{i+1} + e_2`` with
  ``|e_1|, |e_2| <= C L_i / 3`` (``L_i = |P_{i+1} - P_i|``, since ``m <= C L_i``). Then
  ``B(u) = [(1-u)^3 + 3(1-u)^2 u] P_i + [3(1-u) u^2 + u^3] P_{i+1} + 3(1-u)^2 u e_1 + 3(1-u) u^2 e_2``. The first two
  terms are a point on the chord segment, and the rest has length ``<= C L_i u (1-u) <= C L_i / 4``. So every
  point of segment ``i`` lies within ``C L_i / 4`` (0.1875 ``L_i`` for C = 0.75) of the chord ``P_i P_{i+1}``,
  **whatever the view directions**, including a view that opposes the motion (then the segment makes a small
  loop inside that bound). The bound is tight: two opposing directions perpendicular to the chord reach it at
  ``u = 1/2``. ``C`` = 0.75 is the compromise between smooth turns (larger C) and staying close to the polygon
  (``tests/gui/test_gui_spline.py`` measures it on adversarial zig-zags and random directions).

Colour: sample time ``s`` in [0, 1] (0 = the oldest position, 1 = now, equal time per segment) maps to
``viridis(0.25 + 0.75 s)``: blue, then green, then yellow. Older parts are blended toward the viewer background by
up to :data:`FADE_MAX`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

#: Tangent magnitude factor C: m_i = C * (shorter adjacent chord). Deviation bound C/4 of the chord length.
TANGENT_SCALE = 0.75
#: Consecutive positions closer than this (metres) are one control point.
DUP_EPS_M = 1e-9
#: Samples per Bezier segment (dense enough to look smooth at room scale).
SAMPLES_PER_SEGMENT = 24
#: Viridis range used along time: the oldest end is blue (0.25), not purple (0.0).
VIRIDIS_RANGE = (0.25, 1.0)
#: How far the oldest end is blended toward the background (0 = no fade).
FADE_MAX = 0.55

#: Viridis colour map (matplotlib's ``viridis`` at t = k/16, RGB in [0, 1]); linear interpolation in between.
VIRIDIS_TABLE: tuple[tuple[float, float, float], ...] = (
    (0.267004, 0.004874, 0.329415), (0.282327, 0.094955, 0.417331), (0.278826, 0.175490, 0.483397),
    (0.258965, 0.251537, 0.524736), (0.229739, 0.322361, 0.545706), (0.199430, 0.387607, 0.554642),
    (0.172719, 0.448791, 0.557885), (0.149039, 0.508051, 0.557250), (0.127568, 0.566949, 0.550556),
    (0.120638, 0.625828, 0.533488), (0.157851, 0.683765, 0.501686), (0.246070, 0.738910, 0.452024),
    (0.369214, 0.788888, 0.382914), (0.515992, 0.831158, 0.294279), (0.678489, 0.863742, 0.189503),
    (0.845561, 0.887322, 0.099702), (0.993248, 0.906157, 0.143936))


def viridis(t: float | Sequence[float] | np.ndarray) -> np.ndarray:
    """Viridis RGB (float64, [0, 1]) at ``t`` in [0, 1] (clamped): shape ``(3,)`` for a scalar, ``(N, 3)`` for N
    values. Linear interpolation in :data:`VIRIDIS_TABLE` (max error vs matplotlib below 0.02)."""
    tab = np.asarray(VIRIDIS_TABLE, dtype=np.float64)
    tt = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    x = tt * (len(tab) - 1)
    i = np.minimum(np.floor(x).astype(np.int64), len(tab) - 2)
    f = (x - i)[..., None]
    return tab[i] * (1.0 - f) + tab[i + 1] * f


def _unit(v: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(v))
    return None if n <= 1e-12 or not np.isfinite(n) else v / n


def collapse(points: Sequence[Sequence[float]] | np.ndarray, directions: Sequence[Sequence[float]] | np.ndarray,
             eps: float = DUP_EPS_M) -> tuple[np.ndarray, np.ndarray]:
    """``(positions float64[M,3], directions float64[M,3])`` with consecutive duplicate positions (distance <=
    ``eps`` metres) merged; a merged run keeps its latest direction. Directions are returned as given (not yet
    normalised; see :func:`hermite_bezier`)."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    d = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
    if len(p) != len(d):
        raise ValueError(f"{len(p)} positions but {len(d)} directions")
    out_p: list[np.ndarray] = []
    out_d: list[np.ndarray] = []
    for pi, di in zip(p, d):
        if out_p and np.linalg.norm(pi - out_p[-1]) <= eps:
            if _unit(di) is not None:
                out_d[-1] = di          # latest direction wins
            continue
        out_p.append(pi)
        out_d.append(di)
    return (np.asarray(out_p).reshape(-1, 3), np.asarray(out_d).reshape(-1, 3))


@dataclass(frozen=True)
class BezierPath:
    """The curve through ``points`` (collapsed positions, float64[M,3]).

    - ``directions``: float64[M,3] unit tangent directions (the view directions, or the chord fallback).
    - ``magnitudes``: float64[M] tangent magnitudes ``m_i``.
    - ``control``: float64[M-1,4,3] Bezier control points per segment (empty for M < 2).
    """

    points: np.ndarray
    directions: np.ndarray
    magnitudes: np.ndarray
    control: np.ndarray
    scale: float = TANGENT_SCALE

    @property
    def n_segments(self) -> int:
        """Number of Bezier segments (``M - 1``; 0 for fewer than 2 positions)."""
        return int(len(self.control))

    def evaluate(self, seg: int, u: float | np.ndarray) -> np.ndarray:
        """Points of segment ``seg`` at local parameters ``u`` in [0, 1]: ``(3,)`` or ``(N, 3)``."""
        b = self.control[seg]
        uu = np.asarray(u, dtype=np.float64)[..., None]
        w = 1.0 - uu
        return (w ** 3) * b[0] + 3 * (w ** 2) * uu * b[1] + 3 * w * (uu ** 2) * b[2] + (uu ** 3) * b[3]

    def derivative(self, seg: int, u: float) -> np.ndarray:
        """``dB/du`` of segment ``seg`` at local parameter ``u`` (float64[3])."""
        b = self.control[seg]
        w = 1.0 - u
        return 3 * (w ** 2) * (b[1] - b[0]) + 6 * w * u * (b[2] - b[1]) + 3 * (u ** 2) * (b[3] - b[2])

    def deviation_bound(self, seg: int) -> float:
        """Guaranteed max distance (metres) of segment ``seg`` from its chord: ``scale * L / 4``."""
        return self.scale * float(np.linalg.norm(self.points[seg + 1] - self.points[seg])) / 4.0


def hermite_bezier(points: Sequence[Sequence[float]] | np.ndarray,
                   directions: Sequence[Sequence[float]] | np.ndarray, scale: float = TANGENT_SCALE,
                   eps: float = DUP_EPS_M) -> BezierPath:
    """The C1 Hermite curve through ``points`` with tangents along ``directions`` (module docstring).

    ``directions[i]`` is the view direction of the camera at ``points[i]`` (any positive length; normalised here).
    Edge cases: 0 or 1 distinct position gives no segment; a zero direction falls back to the adjacent chord
    (forward chord, or backward at the last point)."""
    if not scale > 0:
        raise ValueError("scale must be > 0")
    p, draw = collapse(points, directions, eps)
    m = len(p)
    dirs = np.zeros((m, 3))
    for i in range(m):
        u = _unit(draw[i])
        if u is None and m >= 2:
            u = _unit(p[i + 1] - p[i]) if i + 1 < m else _unit(p[i] - p[i - 1])
        dirs[i] = u if u is not None else np.zeros(3)
    if m < 2:
        return BezierPath(p, dirs, np.zeros(m), np.zeros((0, 4, 3)), float(scale))
    chord = np.linalg.norm(np.diff(p, axis=0), axis=1)                 # L_i, all > eps after collapse
    left = np.concatenate([[np.inf], chord])
    right = np.concatenate([chord, [np.inf]])
    mags = float(scale) * np.minimum(left, right)
    ctrl = np.zeros((m - 1, 4, 3))
    for i in range(m - 1):
        ctrl[i] = (p[i], p[i] + mags[i] / 3.0 * dirs[i], p[i + 1] - mags[i + 1] / 3.0 * dirs[i + 1], p[i + 1])
    return BezierPath(p, dirs, mags, ctrl, float(scale))


@dataclass(frozen=True)
class SampledPath:
    """Dense samples of a :class:`BezierPath`: ``xyz`` float64[N,3], ``s`` float64[N] time in [0, 1] (0 = oldest),
    ``rgb`` float64[N,3] colours, ``lines`` int64[N-1,2] consecutive index pairs (a LineSet)."""

    xyz: np.ndarray
    s: np.ndarray
    rgb: np.ndarray
    lines: np.ndarray


def time_colors(s: np.ndarray, background: Sequence[float] = (1.0, 1.0, 1.0), fade_max: float = FADE_MAX,
                vrange: tuple[float, float] = VIRIDIS_RANGE) -> np.ndarray:
    """float64[N,3] colours for times ``s`` in [0, 1]: ``viridis(lo + (hi - lo) s)`` blended toward
    ``background`` by ``fade_max * (1 - s)`` (older = paler)."""
    s = np.clip(np.asarray(s, dtype=np.float64), 0.0, 1.0)
    base = viridis(vrange[0] + (vrange[1] - vrange[0]) * s).reshape(-1, 3)
    f = (fade_max * (1.0 - s)).reshape(-1, 1)
    return base * (1.0 - f) + np.asarray(background, dtype=np.float64)[None, :] * f


def sample_path(points: Sequence[Sequence[float]] | np.ndarray, directions: Sequence[Sequence[float]] | np.ndarray,
                samples_per_segment: int = SAMPLES_PER_SEGMENT, background: Sequence[float] = (1.0, 1.0, 1.0),
                fade_max: float = FADE_MAX, scale: float = TANGENT_SCALE) -> SampledPath:
    """Sample the camera path densely and colour it (module docstring). Each segment gets ``samples_per_segment``
    intervals and equal time. With one distinct position the result is that single point (no lines); with none it
    is empty."""
    path = hermite_bezier(points, directions, scale)
    k = max(1, int(samples_per_segment))
    if path.n_segments == 0:
        xyz = path.points.copy()
        s = np.ones(len(xyz))
    else:
        u = np.linspace(0.0, 1.0, k + 1)
        xyz = np.vstack([path.evaluate(i, u if i == 0 else u[1:]) for i in range(path.n_segments)])
        s = np.concatenate([(i + (u if i == 0 else u[1:])) / path.n_segments for i in range(path.n_segments)])
    rgb = time_colors(s, background, fade_max) if len(xyz) else np.zeros((0, 3))
    lines = (np.stack([np.arange(len(xyz) - 1), np.arange(1, len(xyz))], axis=1) if len(xyz) > 1
             else np.zeros((0, 2)))
    return SampledPath(xyz, s, rgb, lines.astype(np.int64))


def camera_path_inputs(cameras: Sequence[dict]) -> tuple[np.ndarray, np.ndarray]:
    """``(eyes float64[N,3], view directions float64[N,3])`` from ``Camera`` dicts (``eye``, ``target``)."""
    eyes = np.asarray([c["eye"] for c in cameras], dtype=np.float64).reshape(-1, 3)
    tg = np.asarray([c["target"] for c in cameras], dtype=np.float64).reshape(-1, 3)
    return eyes, tg - eyes


__all__ = ["BezierPath", "DUP_EPS_M", "FADE_MAX", "SAMPLES_PER_SEGMENT", "SampledPath", "TANGENT_SCALE",
           "VIRIDIS_RANGE", "VIRIDIS_TABLE", "camera_path_inputs", "collapse", "hermite_bezier", "sample_path",
           "time_colors", "viridis"]
