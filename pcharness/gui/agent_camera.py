"""Agent-camera visualisation geometry: camera glyph, frustum, eye-target dash, crop box, trail picking.

Pure numpy over camera model (:mod:`pcharness.render.cameras`); no Open3D import, so every
function here is unit-tested headless. :mod:`pcharness.gui.viz` turns the returned line segments and boxes into
Open3D geometries for the human viewer only.

Conventions: world frame, metres, +Z up. The camera basis is the renderer's
``(right, true_up, forward)``; image corner ``(u, v)`` is in continuous pixel coordinates (origin top-left, x right,
y down), so the four image corners are ``(0, 0)``, ``(W, 0)``, ``(W, H)`` and ``(0, H)``.

Isolation: nothing here touches an engine, a store or a renderer. The geometry is derived only from the
``Camera``/``Box`` dicts carried by ``render`` and ``view_changed`` events.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from pcharness.contracts import Box, Camera
from pcharness.render import cameras

#: Reserved glyph colour (RGB floats in [0, 1]): magenta. Not in the overlay highlight palette's role set: the GUI's
#: selection legend never uses it (see :data:`pcharness.gui.viz.SELECTION_COLORS`).
GLYPH_RGB: tuple[float, float, float] = (1.0, 0.0, 1.0)
#: Trail glyphs: the glyph colour, faded (still legible on the white human-viewer background).
TRAIL_RGB: tuple[float, float, float] = (0.80, 0.40, 0.80)
#: Glyph size as a fraction of the scene diagonal.
GLYPH_FRACTION = 0.03
#: Minimum on-screen glyph size in pixels of the human viewport (keeps it visible when zoomed out).
GLYPH_MIN_PX = 28.0
#: Image corners in continuous pixel coordinates, in the order the frustum functions return world corners.
CORNER_ORDER = ("top_left", "top_right", "bottom_right", "bottom_left")


def image_corners(cam: Camera) -> np.ndarray:
    """float64[4,2] continuous pixel coordinates of the image corners: TL ``(0,0)``, TR ``(W,0)``, BR ``(W,H)``,
    BL ``(0,H)``."""
    W, H = float(cam.width), float(cam.height)
    return np.array([[0.0, 0.0], [W, 0.0], [W, H], [0.0, H]])


def display_depth(cam: Camera) -> float:
    """Depth (metres along ``forward``) at which the frustum's image rectangle is drawn: the target's depth,
    clamped to ``[near, far]``. The rectangle then frames exactly what the agent sees at its target."""
    _, _, fwd = cameras.view_basis(cam)
    d = float(np.dot(np.subtract(cam.target, cam.eye), fwd))
    return float(min(max(d, cam.near), cam.far))


def frustum_corners(cam: Camera, depth: float | None = None) -> np.ndarray:
    """World positions float64[4,3] of the four image corners at ``depth`` metres along ``forward`` (default
    :func:`display_depth`), in :data:`CORNER_ORDER`.

    Perspective: the points on the corner rays through the eye; ortho: the corners of the viewport rectangle (rays are
    parallel to ``forward``). Inverse of ``cameras.project`` on the corners: projecting the result gives
    :func:`image_corners` (tested to 0.5 px). Uses ``cameras.unproject`` so the GUI shares camera model."""
    d = display_depth(cam) if depth is None else float(depth)
    return cameras.unproject(cam, image_corners(cam), np.full(4, d))


@dataclass(frozen=True)
class Frustum:
    """Frustum wireframe of one agent camera (world, metres).

    - ``eye``: float64[3]; ``corners``: float64[4,3] image corners at ``depth`` (:data:`CORNER_ORDER`).
    - ``near_corners``: float64[4,3] the image corners at the near plane (for ortho the box's front face).
    - ``segments``: float64[S,2,3] line segments: perspective = 4 eye->corner rays + the image rectangle; ortho = the
      near rectangle, the far rectangle and 4 parallel edges.
    - ``dash``: float64[D,2,3] dashed eye->target line (dash length ~4% of the eye-target distance, 50% duty).
    """

    projection: str
    eye: np.ndarray
    corners: np.ndarray
    near_corners: np.ndarray
    depth: float
    segments: np.ndarray
    dash: np.ndarray


def _rect(c: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(c[i], c[(i + 1) % 4]) for i in range(4)]


def dashed_segments(a: Sequence[float], b: Sequence[float], n_dashes: int = 12, duty: float = 0.5) -> np.ndarray:
    """float64[n,2,3] dashes from ``a`` to ``b`` (``n_dashes`` dashes, each ``duty`` of its period; starts at ``a``)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if n_dashes < 1:
        raise ValueError("n_dashes must be >= 1")
    t0 = np.arange(n_dashes) / n_dashes
    t1 = t0 + duty / n_dashes
    return np.stack([a + np.outer(t0, b - a), a + np.outer(t1, b - a)], axis=1)


def frustum(cam: Camera, depth: float | None = None) -> Frustum:
    """The :class:`Frustum` of ``cam`` (exact fov/aspect for perspective, the exact ortho box for ortho)."""
    d = display_depth(cam) if depth is None else float(depth)
    eye = np.asarray(cam.eye, dtype=np.float64)
    far_c = frustum_corners(cam, d)
    near_c = frustum_corners(cam, cam.near)
    segs: list[tuple[np.ndarray, np.ndarray]] = []
    if cam.projection == "perspective":
        segs += [(eye, c) for c in far_c]
        segs += _rect(far_c)
    else:
        segs += _rect(near_c) + _rect(far_c) + [(near_c[i], far_c[i]) for i in range(4)]
    return Frustum(cam.projection, eye, far_c, near_c, d, np.array([[s[0], s[1]] for s in segs]),
                   dashed_segments(eye, cam.target))


@dataclass(frozen=True)
class GlyphPose:
    """Pose of the camera glyph: ``eye`` (exactly ``Camera.eye``), ``forward`` = normalize(target - eye),
    ``up`` = ``true_up`` (``up`` made orthogonal to ``forward``), ``right`` = forward x up."""

    eye: np.ndarray
    forward: np.ndarray
    up: np.ndarray
    right: np.ndarray
    target: np.ndarray


def glyph_pose(cam: Camera) -> GlyphPose:
    """The glyph pose of ``cam`` (see :class:`GlyphPose`)."""
    right, true_up, fwd = cameras.view_basis(cam)
    return GlyphPose(np.asarray(cam.eye, dtype=np.float64), fwd, true_up, right,
                     np.asarray(cam.target, dtype=np.float64))


def scene_diagonal(lo: Sequence[float], hi: Sequence[float]) -> float:
    """Length (metres) of the box diagonal ``hi - lo``."""
    return float(np.linalg.norm(np.subtract(hi, lo)))


def world_per_pixel(view_cam: Camera, point: Sequence[float]) -> float:
    """Metres covered by one pixel of ``view_cam`` (the human camera) at ``point``: depth / f for perspective
    (depth clamped to ``near``), 1 / f (= ortho_height / H) for ortho."""
    f = cameras.focal_px(view_cam)
    if view_cam.projection == "ortho":
        return 1.0 / f
    _, _, fwd = cameras.view_basis(view_cam)
    d = float(np.dot(np.subtract(point, view_cam.eye), fwd))
    return max(d, view_cam.near) / f


def glyph_size(scene_diag_m: float, eye: Sequence[float], view_cam: Camera | None = None,
               min_px: float = GLYPH_MIN_PX, fraction: float = GLYPH_FRACTION) -> float:
    """Glyph edge length in metres: ``fraction`` of the scene diagonal, but never smaller than ``min_px`` pixels of
    the human camera ``view_cam`` at the glyph (when given)."""
    s = fraction * float(scene_diag_m)
    if view_cam is not None:
        s = max(s, min_px * world_per_pixel(view_cam, eye))
    return max(s, 1e-4)


@dataclass(frozen=True)
class Glyph:
    """Camera glyph geometry (world, metres), all derived from a :class:`GlyphPose` and a size ``s``.

    - ``body``: float64[8,3] corners of the camera body box, behind the eye (depth ``0.8 s``, width ``s``, height
      ``0.75 s``), ordered ``(x, y, z) in {-,+}^3`` over (right, up, back).
    - ``cone_apex`` (= eye) and ``cone_base``: float64[K,3] rim of the lens cone opening forward (length ``0.6 s``).
    - ``up_tick``: float64[2,3] from the body top centre along ``up`` (``0.6 s``).
    - ``label_pos``: float64[3] where the ``agent r:n`` 3D label goes (above the tick).
    """

    pose: GlyphPose
    size: float
    body: np.ndarray
    cone_apex: np.ndarray
    cone_base: np.ndarray
    up_tick: np.ndarray
    label_pos: np.ndarray

    def segments(self) -> np.ndarray:
        """float64[S,2,3] wireframe of the glyph (box edges, cone rays and rim, up tick)."""
        b = self.body
        edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
        segs = [(b[i], b[j]) for i, j in edges]
        k = len(self.cone_base)
        segs += [(self.cone_apex, self.cone_base[i]) for i in range(0, k, max(1, k // 4))]
        segs += [(self.cone_base[i], self.cone_base[(i + 1) % k]) for i in range(k)]
        segs.append((self.up_tick[0], self.up_tick[1]))
        return np.array([[a, c] for a, c in segs])


def glyph(cam: Camera, size: float, cone_segments: int = 16) -> Glyph:
    """The :class:`Glyph` of ``cam`` with edge length ``size`` metres (see :func:`glyph_size`)."""
    p = glyph_pose(cam)
    s = float(size)
    back = -p.forward
    hw, hh, depth = 0.5 * s, 0.375 * s, 0.8 * s
    corners = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (0, 1):
                corners.append(p.eye + sx * hw * p.right + sy * hh * p.up + sz * depth * back)
    ang = np.linspace(0.0, 2.0 * math.pi, cone_segments, endpoint=False)
    r = 0.35 * s
    base = (p.eye + 0.6 * s * p.forward)[None, :] + r * (np.cos(ang)[:, None] * p.right + np.sin(ang)[:, None] * p.up)
    top = p.eye + hh * p.up + 0.5 * depth * back
    tick = np.stack([top, top + 0.6 * s * p.up])
    return Glyph(p, s, np.array(corners), p.eye.copy(), base, tick, top + 0.85 * s * p.up)


def box_segments(box: Box | dict[str, Any]) -> np.ndarray:
    """float64[12,2,3] edges of an axis-aligned world box (``Box`` or its wire dict ``{"min","max"}``)."""
    lo = np.asarray(box["min"] if isinstance(box, dict) else box.min, dtype=np.float64)
    hi = np.asarray(box["max"] if isinstance(box, dict) else box.max, dtype=np.float64)
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    return np.array([[c[i], c[j]] for i, j in edges])


def pick_trail(view_cam: Camera, click_px: Sequence[float], eyes: Sequence[Sequence[float]],
               max_px: float = 14.0) -> int | None:
    """Index of the trail glyph nearest to a click in the human view, or None.

    ``view_cam``: the human camera (its width/height = the viewport in pixels); ``click_px``: continuous pixel
    position ``(x, y)`` of the click in that viewport; ``eyes``: world eye positions of the trail glyphs. A glyph is
    hit when its projected eye lies within ``max_px`` pixels and in front of the camera; among hits the nearest on
    screen wins, ties go to the later (more recent) glyph."""
    if not len(eyes):
        return None
    uv, depth, _ = cameras.project(view_cam, np.asarray(eyes, dtype=np.float64))
    with np.errstate(invalid="ignore"):
        d = np.hypot(uv[:, 0] - click_px[0], uv[:, 1] - click_px[1])
    ok = np.isfinite(d) & (depth >= view_cam.near) & (d <= max_px)
    if not ok.any():
        return None
    idx = np.flatnonzero(ok)
    best = min(idx, key=lambda i: (round(float(d[i]), 6), -int(i)))
    return int(best)


__all__ = ["CORNER_ORDER", "GLYPH_FRACTION", "GLYPH_MIN_PX", "GLYPH_RGB", "TRAIL_RGB", "Frustum", "Glyph",
           "GlyphPose", "box_segments", "dashed_segments", "display_depth", "frustum", "frustum_corners", "glyph",
           "glyph_pose", "glyph_size", "image_corners", "pick_trail", "scene_diagonal", "world_per_pixel"]
