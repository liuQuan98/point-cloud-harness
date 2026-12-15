"""Agent camera glyph animation: a headless, clock-injectable state machine that moves the glyph from
its current pose to each new agent camera pose along the drawn camera-path curve.

No Open3D, no threads, no wall clock: the caller passes the time ``t`` (seconds, any monotonic
clock) to :meth:`GlyphAnimator.push` and :meth:`GlyphAnimator.sample`. The Open3D layer ticks it from a timer
thread that posts to the GUI main thread; tests use a fake clock. The glyph is GUI-only, so nothing here can reach
the engine or an agent render.

Motion per segment (pose ``k`` -> pose ``k + 1``):

- **Timing.** Linear segment time ``u`` in [0, 1] runs at ``speed / BASE_DURATION_S`` per second; the eased progress
  is ``s = smootherstep(u) = 6u^5 - 15u^4 + 10u^3`` (zero velocity and acceleration at both ends, monotone).
- **Position: uniform speed along the drawn curve.** The glyph does *not* advance by the Hermite segment's
  own parameter (which can be strongly non-uniform, e.g. a small loop when a view opposes the motion). The segment
  of :func:`pcharness.gui.spline.hermite_bezier` over every pose pushed so far is sampled exactly as the viewer
  draws it (:data:`pcharness.gui.spline.SAMPLES_PER_SEGMENT` intervals, ``u = k / n``); the cumulative chord
  lengths of those samples, normalised to [0, 1], give the arc fraction of each sample, and the glyph sits at the
  point of arc fraction ``s`` (linear interpolation between the two neighbouring samples). So the distance travelled
  along the drawn polyline is ``s`` times its length: uniform speed, modulated only by the ease-in/out. Two poses
  with the same eye (a pure rotation) keep the position fixed. When a later pose arrives, the curve's end tangent
  at the newest pose can shorten (``m = C min(adjacent chords)``); the glyph then follows the updated curve, so it
  always lies on what is drawn.
- **Orientation**: the camera frame ``[right, up, -forward]`` is slerped (unit quaternions, shortest arc) at the
  same arc fraction ``s``;
  the eye-target distance and the field of view (or ortho height) interpolate linearly at ``s``. The projection
  switches at ``s = 1/2`` when it changes.
- **Endpoints are exact**: at ``s = 0`` and when a segment completes, the sampled pose is the pushed ``Camera`` dict
  itself.

Queueing: a pose pushed while a segment is still playing doubles the playback speed (1 s -> 0.5 s per segment) and
queues a new segment; every further push while the animation is still behind doubles it again (0.25 s, ...). The
speed change applies from the moment of the push (the remainder of the current segment plays faster too). When the
queue drains completely the speed resets to 1. No pose is ever skipped. A push equal to the last pushed pose (a
``render`` and a ``view_changed`` event for one camera) is ignored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from pcharness.gui import spline

#: Duration of one segment at normal speed, seconds.
BASE_DURATION_S = 1.0
#: Two poses count as equal when their eye, target and up differ by less than this (metres / unit vector).
POSE_EPS = 1e-9


def smootherstep(u: float | np.ndarray) -> float | np.ndarray:
    """``6u^5 - 15u^4 + 10u^3`` for ``u`` clamped to [0, 1] (Perlin's smootherstep)."""
    x = np.clip(u, 0.0, 1.0)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def smootherstep_velocity(u: float | np.ndarray) -> float | np.ndarray:
    """Derivative ``30u^4 - 60u^3 + 30u^2`` (zero at both ends)."""
    x = np.clip(u, 0.0, 1.0)
    return 30.0 * x * x * (x - 1.0) ** 2


# ------------------------------------------------------------------------------------------------ rotations
def _basis(cam: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(right, true_up, forward)`` of a Camera dict (``view_basis``)."""
    from pcharness.contracts import Camera
    from pcharness.render import cameras

    r, u, f = cameras.view_basis(Camera.from_dict(cam))
    return np.asarray(r, float), np.asarray(u, float), np.asarray(f, float)


def mat_to_quat(m: np.ndarray) -> np.ndarray:
    """Unit quaternion ``(w, x, y, z)`` of a proper rotation matrix (Shepperd's method)."""
    t = float(np.trace(m))
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q)


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Rotation matrix of a unit quaternion ``(w, x, y, z)``."""
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp(q0: np.ndarray, q1: np.ndarray, s: float) -> np.ndarray:
    """Spherical linear interpolation of unit quaternions along the shortest arc."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + s * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(min(1.0, d))
    return (math.sin((1 - s) * th) * q0 + math.sin(s * th) * q1) / math.sin(th)


def _frame_quat(cam: dict[str, Any]) -> np.ndarray:
    r, u, f = _basis(cam)
    return mat_to_quat(np.column_stack([r, u, -f]))


def _same_pose(a: dict[str, Any], b: dict[str, Any]) -> bool:
    keys = ("eye", "target", "up")
    try:
        if any(np.linalg.norm(np.subtract(a[k], b[k])) > POSE_EPS for k in keys):
            return False
    except (KeyError, TypeError, ValueError):
        return False
    return all(a.get(k) == b.get(k) for k in ("projection", "fov_v_deg", "ortho_height_m"))


# ------------------------------------------------------------------------------------------------ animator
@dataclass(frozen=True)
class AnimSample:
    """One sample: ``pose`` (a Camera dict), ``speed`` (1, 2, 4, ...), ``queue_len`` (segments not yet finished,
    the playing one included; 0 = at rest), ``segment`` (index k of the segment k -> k+1 playing, or None) and
    ``progress`` (eased ``s`` within it)."""

    pose: dict[str, Any] | None
    speed: float
    queue_len: int
    segment: int | None = None
    progress: float = 1.0

    def __iter__(self):  # ``pose, speed, queue_len = animator.sample(t)``
        return iter((self.pose, self.speed, self.queue_len))


class GlyphAnimator:
    """The glyph animation state machine (module docstring). ``base_s``: seconds per segment at speed 1."""

    def __init__(self, base_s: float = BASE_DURATION_S, scale: float = spline.TANGENT_SCALE,
                 samples_per_segment: int = spline.SAMPLES_PER_SEGMENT) -> None:
        if not base_s > 0:
            raise ValueError("base_s must be > 0")
        self.base_s = float(base_s)
        self.scale = float(scale)
        self.samples_per_segment = max(1, int(samples_per_segment))
        self._arc: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.poses: list[dict[str, Any]] = []
        self.k = 0            # index of the last pose fully reached
        self.u = 0.0          # linear time fraction of segment k -> k+1
        self.speed = 1.0
        self.last_t: float | None = None
        self._path_key: int | None = None
        self._path: Any = None
        self._cidx: list[int] = []

    # ------------------------------------------------------------------------------------------ state
    @property
    def queue_len(self) -> int:
        """Segments not yet finished (the playing one included)."""
        return max(0, len(self.poses) - 1 - self.k)

    @property
    def busy(self) -> bool:
        """True while a segment is playing."""
        return self.queue_len > 0

    def reset(self, poses: Sequence[dict[str, Any]] = (), t: float | None = None) -> None:
        """Jump to rest at the last of ``poses`` (no animation): used when a replay scrubs backwards or a new run
        starts."""
        self.poses = []
        for p in poses:
            if not self.poses or not _same_pose(self.poses[-1], p):
                self.poses.append(dict(p))
        self.k = max(0, len(self.poses) - 1)
        self.u = 0.0
        self.speed = 1.0
        self.last_t = t
        self._path_key = None

    def _advance(self, t: float) -> None:
        if self.last_t is None:
            self.last_t = float(t)
            return
        dt = max(0.0, float(t) - self.last_t)
        self.last_t = max(self.last_t, float(t))
        while dt > 0 and self.k < len(self.poses) - 1:
            rem = (1.0 - self.u) * self.base_s / self.speed
            if dt >= rem:
                dt -= rem
                self.k += 1
                self.u = 0.0
            else:
                self.u += dt * self.speed / self.base_s
                dt = 0.0
        if self.k >= len(self.poses) - 1:
            self.speed = 1.0     # drained: the next pose plays at normal speed

    def push(self, pose: dict[str, Any], t: float) -> bool:
        """Add the agent's new camera pose at time ``t``. Returns False (ignored) when it equals the last pushed
        pose. The first pose is shown at once; later ones queue a segment, doubling the speed when the animation
        is still behind."""
        self._advance(t)
        if self.poses and _same_pose(self.poses[-1], pose):
            return False
        if self.poses and self.busy:
            self.speed *= 2.0
        self.poses.append(dict(pose))
        if len(self.poses) == 1:
            self.k = 0
        return True

    # ------------------------------------------------------------------------------------------ geometry
    def _curve(self) -> tuple[Any, list[int]]:
        """The Hermite path over every pose (cached per pose count) and pose index -> collapsed point index."""
        n = len(self.poses)
        if self._path_key != n:
            eyes, dirs = spline.camera_path_inputs(self.poses)
            self._path = spline.hermite_bezier(eyes, dirs, self.scale)
            cidx, c = [], -1
            for i in range(n):
                if i == 0 or np.linalg.norm(eyes[i] - eyes[i - 1]) > spline.DUP_EPS_M:
                    c += 1
                cidx.append(c)
            self._cidx = cidx
            self._path_key = n
            self._arc = {}
        return self._path, self._cidx

    def segment_samples(self, seg: int) -> tuple[np.ndarray, np.ndarray]:
        """``(xyz float64[n+1,3], arc float64[n+1])`` of curve segment ``seg`` (collapsed index): the samples the
        viewer draws (``u = k / n``, ``n`` = ``samples_per_segment``) and their cumulative chord length normalised to
        [0, 1] (``arc[0] = 0``, ``arc[-1] = 1``; uniform when the segment has zero length)."""
        path, _ = self._curve()
        if seg not in self._arc:
            u = np.linspace(0.0, 1.0, self.samples_per_segment + 1)
            xyz = path.evaluate(seg, u)
            cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))])
            arc = cum / cum[-1] if cum[-1] > 1e-12 else u.copy()
            arc[-1] = 1.0
            self._arc[seg] = (xyz, arc)
        return self._arc[seg]

    def path_points(self) -> tuple[np.ndarray, np.ndarray]:
        """``(eyes, view directions)`` of every pose: the control data of the drawn camera-path curve."""
        return spline.camera_path_inputs(self.poses)

    def position(self, k: int, s: float) -> np.ndarray:
        """Eye position at arc fraction ``s`` in [0, 1] of segment ``k -> k+1``: the point of the drawn polyline
        (:meth:`segment_samples`) at distance ``s * length`` from the start (linear between samples)."""
        _, cidx = self._curve()
        a, b = cidx[k], cidx[k + 1]
        if a == b:
            return np.asarray(self.poses[k + 1]["eye"], dtype=np.float64)
        xyz, arc = self.segment_samples(a)
        s = min(1.0, max(0.0, float(s)))
        i = int(np.clip(np.searchsorted(arc, s, side="right") - 1, 0, len(arc) - 2))
        span = arc[i + 1] - arc[i]
        f = 0.0 if span <= 0 else (s - arc[i]) / span
        return xyz[i] + f * (xyz[i + 1] - xyz[i])

    def interpolate(self, k: int, s: float) -> dict[str, Any]:
        """The pose at eased progress ``s`` in [0, 1] of segment ``k -> k+1`` (exact pushed dicts at the ends): eye at
        arc fraction ``s`` of the drawn segment, orientation slerped at ``s``."""
        p0, p1 = self.poses[k], self.poses[k + 1]
        if s <= 0.0:
            return dict(p0)
        if s >= 1.0:
            return dict(p1)
        eye = self.position(k, s)
        rot = quat_to_mat(slerp(_frame_quat(p0), _frame_quat(p1), s))
        right, up, back = rot[:, 0], rot[:, 1], rot[:, 2]
        d0 = float(np.linalg.norm(np.subtract(p0["target"], p0["eye"])))
        d1 = float(np.linalg.norm(np.subtract(p1["target"], p1["eye"])))
        dist = (1 - s) * d0 + s * d1
        out = dict(p1 if s >= 0.5 else p0)
        out["eye"] = [float(x) for x in eye]
        out["target"] = [float(x) for x in eye - back * dist]
        out["up"] = [float(x) for x in up]
        for key in ("fov_v_deg", "ortho_height_m"):
            if p0.get(key) is not None and p1.get(key) is not None:
                out[key] = (1 - s) * float(p0[key]) + s * float(p1[key])
        return out

    def sample(self, t: float) -> AnimSample:
        """The glyph pose at time ``t`` (advances the state; ``t`` never goes backwards)."""
        self._advance(t)
        if not self.poses:
            return AnimSample(None, self.speed, 0)
        if self.k >= len(self.poses) - 1:
            return AnimSample(dict(self.poses[-1]), self.speed, 0)
        s = float(smootherstep(self.u))
        return AnimSample(self.interpolate(self.k, s), self.speed, self.queue_len, self.k, s)


__all__ = ["AnimSample", "BASE_DURATION_S", "GlyphAnimator", "mat_to_quat", "quat_to_mat", "slerp", "smootherstep",
           "smootherstep_velocity"]
