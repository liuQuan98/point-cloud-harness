"""Click-to-hint and human-camera conversion between Open3D and the contract ``Camera``.

Headless and unit-tested; Open3D is not imported here (camera matrices come in as numpy arrays).

Flow (Ctrl+click in the viewer):

1. :func:`snapshot_human_view` freezes the human view at the click: its ``Camera`` (from the SceneWidget's model
   and projection matrices, :func:`camera_from_o3d`), the viewport size, the scene state's ``scene_rev`` and
   ``membership_rev``, and an exact ID/depth pass of that camera from a **GUI-owned** CPU z-buffer ``Renderer``
  . The engine's renderer is never used (isolation rule).
2. :func:`pick_hint` picks exactly through ``pick`` against that snapshot, giving a :class:`PendingHint`
   (stable point IDs, the picked point, and the source view record bound to the snapshot revision).
3. When the next chat message is sent, :func:`bind_hint` turns it into a runtime :class:`~pcharness.runtime.Hint`
   for ``engine.inject_human``, or raises :class:`StaleHintError` when the geometry changed (``scene_rev``) since the
   snapshot: a hint made on old geometry is rejected, never silently re-targeted.

Pixels are ``[x, y]`` (zero-based, origin top-left); a click at widget-local coordinates
``(x, y)`` maps to pixel ``[floor(x), floor(y)]`` of a camera whose size is the viewport size (the human view is
not letterboxed, so no rescaling is needed; :func:`map_click` handles a displayed scale).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from pcharness.contracts import Camera, PickResult, RenderRecord
from pcharness.render import cameras
from pcharness.render.picking import pick
from pcharness.runtime.context import Hint

#: Default splat size of the hint ID pass, pixels (the GUI's live point size).
HINT_POINT_SIZE_PX = 2.0
#: Default pick radius, pixels (protocol ``select.pick`` allows 0-16): forgiving for a mouse click.
HINT_RADIUS_PX = 4


class StaleHintError(ValueError):
    """A pending hint was made at another ``scene_rev`` than the current one; it is not attached."""


# ------------------------------------------------------------------------------------------------ camera conversion

def camera_from_o3d(model: Any, projection: Any, width: int, height: int, near: float, far: float,
                    target_distance: float = 1.0) -> Camera:
    """Contract ``Camera`` from an Open3D camera's ``get_model_matrix()`` (camera-to-world; columns right, up, back,
    eye) and ``get_projection_matrix()`` (OpenGL convention), for a viewport of ``width`` x ``height`` pixels.

    Perspective iff ``projection[3, 3] == 0``: ``fov_v = 2 atan(1 / P[1,1])``. Ortho: ``ortho_height = 2 / P[1,1]``.
    The target is ``eye + target_distance * forward`` (only the direction matters for the projection). Filament's
    perspective matrix has an infinite far plane, so ``far`` is passed in (``Camera.get_far()``)."""
    M = np.asarray(model, dtype=np.float64).reshape(4, 4)
    P = np.asarray(projection, dtype=np.float64).reshape(4, 4)
    right, up, back, eye = M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3]
    fwd = -back / np.linalg.norm(back)
    up = up / np.linalg.norm(up)
    target = eye + float(target_distance) * fwd
    far = max(float(far), float(near) * 2.0)
    if abs(P[3, 3]) < 1e-9:
        fov = math.degrees(2.0 * math.atan(1.0 / P[1, 1]))
        return Camera("perspective", tuple(eye), tuple(target), tuple(up), fov, None, int(width), int(height),
                      float(near), far)
    return Camera("ortho", tuple(eye), tuple(target), tuple(up), None, 2.0 / P[1, 1], int(width), int(height),
                  float(near), far)


def o3d_matrices(cam: Camera) -> tuple[np.ndarray, np.ndarray]:
    """``(model, projection)`` float64[4,4] Open3D matrices that :func:`camera_from_o3d` maps back to ``cam``'s
    projection (perspective far plane infinite, as Filament builds it). For tests and camera restore."""
    right, up, fwd = cameras.view_basis(cam)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = right, up, -fwd, cam.eye
    P = np.zeros((4, 4))
    aspect = cam.width / cam.height
    if cam.projection == "perspective":
        f = 1.0 / math.tan(math.radians(cam.fov_v_deg) / 2.0)
        P[0, 0], P[1, 1], P[2, 2], P[2, 3], P[3, 2] = f / aspect, f, -1.0, -2.0 * cam.near, -1.0
    else:
        hh = cam.ortho_height_m / 2.0
        n, fa = cam.near, cam.far
        P[0, 0], P[1, 1] = 1.0 / (hh * aspect), 1.0 / hh
        P[2, 2], P[2, 3], P[3, 3] = -2.0 / (fa - n), -(fa + n) / (fa - n), 1.0
    return M, P


def map_click(widget_xy: Sequence[float], frame_size: Sequence[int],
              image_size: Sequence[int]) -> tuple[int, int] | None:
    """Pixel ``[x, y]`` of an image of ``image_size`` (W, H) displayed stretched over a frame of ``frame_size``
    for a click at frame-local ``widget_xy``; None outside the frame."""
    fx, fy = float(widget_xy[0]), float(widget_xy[1])
    fw, fh = float(frame_size[0]), float(frame_size[1])
    if not (0 <= fx < fw and 0 <= fy < fh):
        return None
    W, H = int(image_size[0]), int(image_size[1])
    return min(W - 1, int(math.floor(fx * W / fw))), min(H - 1, int(math.floor(fy * H / fh)))


# ------------------------------------------------------------------------------------------------ snapshot / pick

@dataclass
class HumanViewSnapshot:
    """The human view frozen at a Ctrl+click: ``record`` (a ``RenderRecord`` with ``render_id=None`` describing the
    human camera, point size, background and ``scene_rev``), the exact ``ids``/``depth`` buffers of that view, and
    the store revisions at snapshot time. Owned by the GUI; never registered with the engine."""

    record: RenderRecord
    ids: np.ndarray
    depth: np.ndarray
    scene_rev: int
    membership_rev: int

    @property
    def camera(self) -> Camera:
        """The human camera (viewport size = width/height)."""
        return self.record.camera


@dataclass
class PendingHint:
    """A picked hint waiting for the next chat message.

    ``point_ids`` int64 (stable point IDs; currently the one picked point), ``xyz`` the picked point (world,
    metres), ``pixel`` the clicked pixel, ``pick`` the renderer's :class:`PickResult`, ``view_record`` the source human
    view (``RenderRecord.to_dict()`` plus ``"source": "human_view"``), ``scene_rev`` the revision it is bound to."""

    point_ids: np.ndarray
    xyz: tuple[float, float, float]
    pixel: tuple[int, int]
    pick: PickResult
    view_record: dict[str, Any]
    scene_rev: int
    extra: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> str:
        """One-line description for the chat box."""
        x, y, z = self.xyz
        return (f"hint: point {int(self.point_ids[0])} at ({x:.2f}, {y:.2f}, {z:.2f}) m, pixel {list(self.pixel)}, "
                f"scene_rev {self.scene_rev}")


def snapshot_human_view(state: Any, camera: Camera, *, point_size_px: float = HINT_POINT_SIZE_PX,
                        renderer: Any = None, crop: Any = None) -> HumanViewSnapshot:
    """Freeze the human view of ``state`` (a ``SceneState``) through ``camera`` (viewport-sized). ``renderer``: a
    GUI-owned :class:`pcharness.render.Renderer` (default: a new CPU one); never pass the engine's renderer."""
    from pcharness.render import Renderer, RenderOpts

    r = renderer if renderer is not None else Renderer(camera.width, camera.height, backend="cpu")
    rec, images = r.render(state, camera, RenderOpts(point_size_px=point_size_px, crop=crop))
    return HumanViewSnapshot(rec, images["ids"], images["depth"], int(state.rev),
                             int(getattr(state, "membership_rev", 0)))


def pick_hint(snapshot: HumanViewSnapshot, pixel: Sequence[int], state: Any,
              radius_px: int = HINT_RADIUS_PX) -> PendingHint | None:
    """Exact pick at ``pixel`` of the snapshot. Returns None on a miss. Raises
    :class:`StaleHintError` when ``state.rev`` already differs from the snapshot's (``STALE_RENDER``)."""
    from pcharness.render.picking import StaleRenderError

    try:
        res = pick(snapshot.record, snapshot.ids, snapshot.depth, [int(pixel[0]), int(pixel[1])], int(radius_px),
                   state=state)
    except StaleRenderError as e:
        raise StaleHintError(f"the human view snapshot is stale: {e}") from None
    if res.status == "miss" or res.point_id is None:
        return None
    view = {**snapshot.record.to_dict(), "source": "human_view", "pixel": [int(pixel[0]), int(pixel[1])],
            "membership_rev": snapshot.membership_rev}
    return PendingHint(np.array([res.point_id], dtype=np.int64), tuple(float(v) for v in res.xyz),
                       (int(pixel[0]), int(pixel[1])), res, view, snapshot.scene_rev)


def bind_hint(pending: PendingHint, state: Any) -> Hint:
    """The runtime :class:`Hint` for ``engine.inject_human``. Raises :class:`StaleHintError` when the scene's
    geometry revision changed since the snapshot (the hint would point at moved or deleted points)."""
    cur = int(state.rev)
    if cur != int(pending.scene_rev):
        raise StaleHintError(f"hint discarded: it was made at scene_rev {pending.scene_rev}, the scene is now at "
                             f"scene_rev {cur}; Ctrl+click again")
    return Hint(point_ids=np.asarray(pending.point_ids, dtype=np.int64), view_record=dict(pending.view_record))


__all__ = ["HINT_POINT_SIZE_PX", "HINT_RADIUS_PX", "HumanViewSnapshot", "PendingHint", "StaleHintError",
           "bind_hint", "camera_from_o3d", "map_click", "o3d_matrices", "pick_hint", "snapshot_human_view"]
