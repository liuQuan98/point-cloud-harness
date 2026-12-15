"""Locked-3D agent view: an Open3D scene camera and point cloud styled exactly like one agent render.

:func:`locked3d_params` is pure (tested against the render record); :func:`apply_camera` and
:func:`build_point_cloud` act on any ``open3d.visualization.rendering.Open3DScene`` and its ``Camera``, which is what
both the GUI's ``SceneWidget.scene`` and an ``OffscreenRenderer.scene`` are. The headless fidelity test renders
through exactly these functions with an ``OffscreenRenderer``.

What "same styling" means here (RenderRecord fields): projection, vertical fov or ortho height, eye, target, up
(``true_up``), near, far, aspect ``width:height``, ``point_size_px`` (square unlit splats), ``background``,
``color_mode``, ``crop``, the cutaway (the hidden set persisted as ``cutaway_hidden`` in the render's ``ids`` ``.npz``;
recomputed with ``cutaway_mask`` over deterministic plane proposals, seed 0, as
the tool layer does, only for old runs without it), the isolated close-up (``RenderRecord.isolated``;
``hidden_note`` is parsed only for old records without the key), and the highlighted memberships. Marks become 3D
labels at an anchor point of each marked candidate.

Known residual differences vs the stored PNG (the exact image stays the ground truth): the corner annotations
(scale bar, axis glyph) and mark labels are 2D overlays of the PNG only; the GPU rasterises a few splat edges 1 px
away from the CPU z-buffer; and highlight silhouettes (1 px outlines in
image space) are not drawn.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from pcharness.contracts import Box, Camera, CutawaySpec, Handle, RenderRecord
from pcharness.render import cameras
from pcharness.render.colors import point_colors
from pcharness.render.overlays import HIGHLIGHT_PALETTE, TINT_ALPHA
from pcharness.render.renderer import drawable_mask

#: Geometry name of the locked-3D point cloud in the Open3D scene.
LOCKED_GEOMETRY = "pch_locked3d_points"


def srgb_encode(c: float) -> float:
    """Linear [0, 1] -> sRGB-encoded [0, 1]. Filament linearises the background colour (the unlit point colours pass
    through unchanged), so the background is pre-encoded to match the CPU renderer's grey (as o3d backend)."""
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1.0 / 2.4) - 0.055


@dataclass(frozen=True)
class Locked3D:
    """Open3D camera and style parameters reproducing one render record.

    ``projection``; ``fov_v_deg`` (perspective) or ``ortho_half`` = (left, right, bottom, top) metres (ortho);
    ``aspect`` = width / height; ``near``/``far``; ``eye``/``target``/``up`` (``up`` is the record camera's
    ``true_up``, which leaves the view basis unchanged); ``width``/``height`` (the forced viewport aspect);
    ``point_size_px``; ``background`` (record RGB floats) and ``background_o3d`` (sRGB-encoded RGBA for Filament);
    ``color_mode``; ``crop``; ``cutaway``; ``highlight`` handles; ``isolated``; ``marks`` (alias -> handle)."""

    projection: str
    fov_v_deg: float | None
    ortho_half: tuple[float, float, float, float] | None
    aspect: float
    near: float
    far: float
    eye: tuple[float, float, float]
    target: tuple[float, float, float]
    up: tuple[float, float, float]
    width: int
    height: int
    point_size_px: float
    background: tuple[float, ...]
    background_o3d: tuple[float, float, float, float]
    color_mode: str
    crop: Box | None
    cutaway: CutawaySpec | None
    highlight: tuple[str, ...]
    isolated: bool
    marks: dict[int, str]

    def camera(self) -> Camera:
        """The contract ``Camera`` these parameters describe (equal projection to the record's camera)."""
        if self.projection == "perspective":
            return Camera("perspective", self.eye, self.target, self.up, self.fov_v_deg, None, self.width,
                          self.height, self.near, self.far)
        return Camera("ortho", self.eye, self.target, self.up, None, self.ortho_half[3] - self.ortho_half[2],
                      self.width, self.height, self.near, self.far)


def _is_isolated(record: RenderRecord | dict[str, Any], rec: RenderRecord) -> bool:
    """``record.isolated``; for an old record dict without the key (or a False flag on a
    ``RenderRecord`` built from one), the ``hidden_note`` fallback."""
    if isinstance(record, dict) and "isolated" in record:
        return bool(record["isolated"])
    return rec.isolated or bool(rec.hidden_note and "isolated:" in rec.hidden_note)


def locked3d_params(record: RenderRecord | dict[str, Any]) -> Locked3D:
    """The :class:`Locked3D` parameters of a render record (a ``RenderRecord`` or its dict from a ``render``
    event)."""
    rec = record if isinstance(record, RenderRecord) else RenderRecord.from_dict(record)
    cam = rec.camera
    _, true_up, _ = cameras.view_basis(cam)
    half = None
    if cam.projection == "ortho":
        hh = cam.ortho_height_m / 2.0
        hw = hh * cam.width / cam.height
        half = (-hw, hw, -hh, hh)
    bg = tuple(float(c) for c in rec.background)
    return Locked3D(
        projection=cam.projection, fov_v_deg=cam.fov_v_deg, ortho_half=half, aspect=cam.width / cam.height,
        near=cam.near, far=cam.far, eye=tuple(cam.eye), target=tuple(cam.target), up=tuple(float(v) for v in true_up),
        width=cam.width, height=cam.height, point_size_px=rec.point_size_px, background=bg,
        background_o3d=(srgb_encode(bg[0]), srgb_encode(bg[1]), srgb_encode(bg[2]), 1.0), color_mode=rec.color_mode,
        crop=rec.crop, cutaway=rec.cutaway, highlight=tuple(str(h) for h in rec.highlight),
        isolated=_is_isolated(record, rec),
        marks={int(k): str(v) for k, v in rec.marks.items()})


# ------------------------------------------------------------------------------------------------ memberships

class MembershipResolver:
    """``resolve(handle_str) -> int64 point IDs | None`` for highlighted handles and marked candidates.

    - :meth:`from_engine`: live (store selections/objects, engine proposal sets; read-only access).
    - :meth:`from_run_dir`: replay (``artifacts/ps_<n>.npz`` and ``selection.create`` payloads of
      ``command_committed`` events; a Mask3D run's proposal set whose artifact is missing is rebuilt from its mask
      file when that is exact, see :func:`pcharness.segment.mask3d_runs.rebuild_proposal_set`).
    """

    def __init__(self, fn: Callable[[str], np.ndarray | None]) -> None:
        self._fn = fn

    def __call__(self, handle: str) -> np.ndarray | None:
        try:
            return self._fn(str(handle))
        except Exception:  # noqa: BLE001  (an unresolvable handle is simply not styled)
            return None

    @classmethod
    def from_engine(cls, engine: Any) -> "MembershipResolver":
        """Resolver over a live engine (reads ``engine.store.state`` and ``engine.proposal_sets``)."""
        def fn(h: str) -> np.ndarray | None:
            hd = Handle.parse(h)
            st = engine.store.state
            if hd.kind in ("sel", "obj"):
                table = st.selections if hd.kind == "sel" else st.objects
                return np.asarray(table[hd].ids, dtype=np.int64) if hd in table else None
            if hd.kind == "ps" and hd.is_candidate:
                e = engine.proposal_sets.get(hd.parent)
                return None if e is None else np.asarray(e.candidates.get(hd.sub_n), dtype=np.int64)
            return None
        return cls(fn)

    @classmethod
    def from_run_dir(cls, root: str | Path, events: list[Any] | None = None, mask3d_usage: Any = None,
                     mask3d_masks: Any = None) -> "MembershipResolver":
        """Resolver over a run directory (playback; never executes). The run's own ``artifacts/ps_<n>.npz`` always
        wins; ``mask3d_usage``/``mask3d_masks`` (:mod:`pcharness.segment.mask3d_runs`) are only the fallback for a
        missing artifact of a mask3d proposal set."""
        root = Path(root)
        rebuilt: dict[int, dict[int, np.ndarray] | None] = {}
        sels: dict[str, np.ndarray] = {}
        for ev in events or []:
            p = ev.payload if hasattr(ev, "payload") else ev.get("payload", {})
            t = ev.type.value if hasattr(ev, "type") else ev.get("type")
            if t == "command_committed" and (p.get("command") or {}).get("kind") == "selection.create":
                for h in (p.get("result") or {}).get("created") or []:
                    sels[str(h)] = np.asarray(p["command"]["payload"].get("ids", []), dtype=np.int64)

        def fn(h: str) -> np.ndarray | None:
            hd = Handle.parse(h)
            if hd.kind in ("sel", "obj"):
                return sels.get(h)
            if hd.kind == "ps" and hd.is_candidate:
                f = root / "artifacts" / f"ps_{hd.n}.npz"
                if not f.exists():
                    if mask3d_masks is None:
                        return None
                    if hd.n not in rebuilt:
                        from pcharness.segment.mask3d_runs import rebuild_proposal_set

                        rebuilt[hd.n] = rebuild_proposal_set(root, hd.n, mask3d_usage, mask3d_masks,
                                                             mask3d_masks.n_points)
                    got = rebuilt[hd.n]
                    return None if got is None else got.get(hd.sub_n)
                with np.load(f) as z:
                    key = f"c{hd.sub_n}"
                    return np.asarray(z[key], dtype=np.int64) if key in z else None
            return None
        return cls(fn)


# ------------------------------------------------------------------------------------------------ point cloud

def stored_cutaway_hidden(run_root: str | Path | None, record: RenderRecord | dict[str, Any]) -> np.ndarray | None:
    """The persisted cutaway hidden set (int64 canonical point IDs, sorted) of a render: ``cutaway_hidden`` in the
    record's ``ids`` ``.npz``. None when the run root, the file or the key is missing (old runs:
    :func:`cutaway_keep` then recomputes)."""
    if run_root is None:
        return None
    variants = record.variants if isinstance(record, RenderRecord) else (record.get("variants") or {})
    rel = variants.get("ids")
    if not rel:
        return None
    f = Path(run_root) / rel
    if not f.exists():
        return None
    try:
        with np.load(f) as z:
            return np.asarray(z["cutaway_hidden"], dtype=np.int64) if "cutaway_hidden" in z.files else None
    except (OSError, ValueError):
        return None


def cutaway_keep(state: Any, params: Locked3D, seed: int = 0, hidden: np.ndarray | None = None) -> np.ndarray | None:
    """bool[N] of points kept by the record's ``cutaway: auto`` (None when there is no cutaway). ``hidden``: the
    persisted hidden set (:func:`stored_cutaway_hidden`); when it is None (old runs) the set is recomputed with the
    tool layer's rule: ``planes`` proposals (``seed``) and ``cutaway_mask`` for this camera and crop."""
    if params.cutaway is None or params.cutaway.mode != "auto":
        return None
    if hidden is not None:
        keep = np.ones(len(state.xyz), dtype=bool)
        h = np.asarray(hidden, dtype=np.int64)
        keep[h[(h >= 0) & (h < keep.size)]] = False
        return keep
    from pcharness import segment
    from pcharness.render import overlays

    drawn = drawable_mask(state, params.crop)
    planes = segment.propose(state, "planes", seed=seed)
    hide, _, _ = overlays.cutaway_mask(state, params.camera(), drawn, planes, None)
    return ~hide


def build_point_cloud(state: Any, params: Locked3D, resolve: Callable[[str], np.ndarray | None] | None = None,
                      keep: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(point_ids int64[M], xyz float64[M,3], colours uint8[M,3])`` drawn by the locked-3D view.

    Points: drawable (active, inside ``crop``, display subsample) and in ``keep`` (cutaway); for an isolated record
    only the highlighted members. Colours: ``color_mode`` via ``point_colors``, then tint/dim of
    the ``highlight`` memberships resolved through ``resolve`` (first membership wins on overlaps)."""
    mask = drawable_mask(state, params.crop)
    if keep is not None:
        mask &= keep
    n = len(state.xyz)
    members: list[np.ndarray] = []
    for h in params.highlight:
        ids = resolve(h) if resolve is not None else None
        if ids is not None:
            ids = np.asarray(ids, dtype=np.int64)
            members.append(ids[(ids >= 0) & (ids < n)])
    if params.isolated and members:
        iso = np.zeros(n, dtype=bool)
        for ids in members:
            iso[ids] = True
        mask &= iso
    pid = np.flatnonzero(mask).astype(np.int64)
    colours, _ = point_colors(state, pid, params.color_mode)
    colours = colours.astype(np.uint8).copy()
    if members:
        owner = np.full(n, -1, dtype=np.int64)
        for i in range(len(members) - 1, -1, -1):  # first membership wins
            owner[members[i]] = i
        own = owner[pid]
        other = own < 0
        px = colours[other].astype(np.float64)
        lum = px @ np.array([0.299, 0.587, 0.114])
        colours[other] = np.round(0.55 * (0.5 * px + 0.5 * lum[:, None]) + 0.45 * 70.0).astype(np.uint8)
        for i in range(len(members)):
            m = own == i
            col = np.asarray(HIGHLIGHT_PALETTE[i % len(HIGHLIGHT_PALETTE)], dtype=np.float64)
            colours[m] = np.round(colours[m] * (1.0 - TINT_ALPHA) + col * TINT_ALPHA).astype(np.uint8)
    return pid, np.asarray(state.xyz, dtype=np.float64)[pid], colours


def mark_anchors(state: Any, params: Locked3D, resolve: Callable[[str], np.ndarray | None]) -> dict[int, np.ndarray]:
    """``{alias: xyz}`` 3D label anchors for the record's marks: the active member nearest the member centroid
    (always on the candidate's own surface)."""
    out: dict[int, np.ndarray] = {}
    act = np.asarray(state.active, dtype=bool)
    xyz = np.asarray(state.xyz, dtype=np.float64)
    for alias, h in sorted(params.marks.items()):
        ids = resolve(h)
        if ids is None:
            continue
        ids = np.asarray(ids, dtype=np.int64)
        ids = ids[act[ids]]
        if ids.size == 0:
            continue
        pts = xyz[ids]
        out[alias] = pts[int(np.argmin(np.linalg.norm(pts - pts.mean(axis=0), axis=1)))]
    return out


# ------------------------------------------------------------------------------------------------ Open3D side

def apply_projection(o3d_camera: Any, params: Locked3D) -> None:
    """Set only the record's projection (perspective vertical fov + aspect, or the ortho box; near, far) on an Open3D
    ``rendering.Camera``; the pose is left as it is."""
    import open3d.visualization.rendering as R

    if params.projection == "ortho":
        l, r, b, t = params.ortho_half
        o3d_camera.set_projection(R.Camera.Projection.Ortho, l, r, b, t, params.near, params.far)
    else:
        o3d_camera.set_projection(params.fov_v_deg, params.aspect, params.near, params.far,
                                  R.Camera.FovType.Vertical)


def apply_camera(o3d_camera: Any, params: Locked3D) -> None:
    """Set an Open3D ``rendering.Camera`` (``SceneWidget.scene.camera`` or ``OffscreenRenderer.scene.camera``) to the
    record's projection and pose. The viewport must already have the record's aspect (the GUI fits 640:478)."""
    apply_projection(o3d_camera, params)
    o3d_camera.look_at(list(params.target), list(params.eye), list(params.up))


class LockedViewSync:
    """Keeps an Open3D ``SceneWidget``'s camera equal to a locked-3D render record.

    Why it is needed (Open3D 0.18 ``SceneWidget``, C++):

    - The widget's mouse interactor orbits about its own *centre of rotation*, which only ``setup_camera``,
      ``SceneWidget.look_at``, a double-click or the ``center_of_rotation`` property change. Setting
      ``scene.camera`` directly (as :func:`apply_camera` does) leaves it at the human view's old centre, so the first
      drag swung the locked view about the wrong point. :meth:`lock` sets it to the record's target.
    - ``SceneWidget.look_at`` itself is not used: it also resets the projection (perspective, frame aspect, its own
      near/far planes).
    - When the widget's frame changes size (entering locked mode shrinks it to the fitted image rectangle, a window
      resize), the next ``Draw`` resets the projection to ``perspective(GetFieldOfView(), frame aspect, near, far)``
      - an ortho record silently became a perspective view. :meth:`frame_set` notes a size change and :meth:`tick`
      (call it from the window's tick, which runs after that ``Draw``) re-applies the record's projection. The pose,
      which ``Draw`` does not touch and the user may have orbited since, is kept.

    Usage: ``lock(widget, params)`` once per record; ``frame_set((w, h))`` from every layout; ``tick(widget)`` from
    every window tick; ``release()`` when locked mode ends."""

    def __init__(self) -> None:
        self.params: Locked3D | None = None
        self.frame: tuple[int, int] | None = None
        self.pending = False

    def lock(self, widget: Any, params: Locked3D) -> None:
        """Set ``widget.scene.camera`` to the record (projection, eye, target, up, near, far) and the widget's centre
        of rotation to the record's target. Re-applies the projection once more at the next :meth:`tick` (a frame
        change may still be waiting for its ``Draw``)."""
        apply_camera(widget.scene.camera, params)
        widget.center_of_rotation = np.asarray(params.target, dtype=np.float32)
        self.params = params
        self.pending = True

    def frame_set(self, size: tuple[int, int]) -> None:
        """The widget's frame was set to ``size`` (w, h) pixels by a layout."""
        size = (int(size[0]), int(size[1]))
        if size != self.frame:
            self.frame = size
            if self.params is not None:
                self.pending = True

    def tick(self, widget: Any) -> bool:
        """Re-apply the record's projection after a frame change (keeps the pose). True when it did."""
        if not (self.pending and self.params is not None):
            return False
        self.pending = False
        apply_projection(widget.scene.camera, self.params)
        return True

    def release(self) -> None:
        """Locked mode ended: stop re-applying."""
        self.params = None
        self.pending = False


def point_material(point_size_px: float) -> Any:
    """Unlit point material of ``point_size_px`` pixels (square splats, colours passed through)."""
    import open3d.visualization.rendering as R

    m = R.MaterialRecord()
    m.shader = "defaultUnlit"
    m.point_size = float(point_size_px)
    return m


def show_locked3d(scene: Any, state: Any, params: Locked3D, resolve: Callable[[str], np.ndarray | None] | None = None,
                  keep: np.ndarray | None = None, point_scale: float = 1.0) -> int:
    """Populate ``scene`` (an ``Open3DScene``) with the locked-3D point cloud and background, and set its camera.
    ``point_scale``: display pixels per image pixel (the letterboxed viewport height / record height), so splats
    keep their size relative to the image. Post-processing is turned off (no tone mapping), as in o3d
    backend. Returns the number of points drawn."""
    import open3d as o3d

    _, xyz, colours = build_point_cloud(state, params, resolve, keep)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    pc.colors = o3d.utility.Vector3dVector(colours.astype(np.float64) / 255.0)
    if scene.has_geometry(LOCKED_GEOMETRY):
        scene.remove_geometry(LOCKED_GEOMETRY)
    scene.add_geometry(LOCKED_GEOMETRY, pc, point_material(params.point_size_px * point_scale))
    scene.set_background(list(params.background_o3d))
    scene.view.set_post_processing(False)
    apply_camera(scene.camera, params)
    return len(xyz)


__all__ = ["LOCKED_GEOMETRY", "Locked3D", "LockedViewSync", "MembershipResolver", "apply_camera", "apply_projection",
           "build_point_cloud", "cutaway_keep", "locked3d_params", "mark_anchors", "point_material", "show_locked3d",
           "srgb_encode", "stored_cutaway_hidden"]
