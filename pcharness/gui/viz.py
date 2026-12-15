"""GUI-only Open3D geometry: the live scene cloud with selection highlights, and the agent-camera layer (glyph,
frustum, eye-target dash, crop box, trail).

Every function here writes into an ``open3d.visualization.rendering.Open3DScene`` that belongs to the
GUI (``SceneWidget.scene``; in tests an ``OffscreenRenderer.scene``) and never into anything the engine owns: the
engine's store, renderer and observations are never touched (isolation rule, tested). Open3D is imported lazily so
this module imports without a display.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from pcharness.contracts import Camera
from pcharness.gui import agent_camera as ac
from pcharness.render.colors import point_colors

#: Selection/object legend colours (uint8 RGB). Magenta is reserved for the agent glyph and never used here.
SELECTION_COLORS: tuple[tuple[int, int, int], ...] = (
    (255, 140, 0), (0, 150, 255), (255, 225, 0), (40, 205, 80), (240, 50, 50), (0, 210, 200), (150, 90, 40),
    (120, 120, 255))
#: Geometry names owned by the live-scene and agent layers (prefixes); nothing else is ever removed.
SCENE_GEOMETRY = "pch_scene_points"
AGENT_PREFIX = "pch_agent_"
#: Highlight blend factor for selections in the live view.
SELECTION_ALPHA = 0.6
#: Human viewer background. Agent renders and locked 3D keep the agent's own background.
HUMAN_BG: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
#: Agent crop box colour (dark amber: legible on white).
CROP_RGB: tuple[float, float, float] = (0.85, 0.45, 0.0)
#: Outcome overlays: grounded points (red), ground truth (green), the END marker (yellow ball, dark label).
GROUND_RGB: tuple[float, float, float] = (0.90, 0.05, 0.05)
GT_RGB: tuple[float, float, float] = (0.05, 0.70, 0.15)
END_RGB: tuple[float, float, float] = (1.0, 0.85, 0.0)
LABEL_DARK: tuple[float, float, float] = (0.10, 0.10, 0.12)
#: Geometry name prefix of the outcome / ground-truth overlays.
OVERLAY_PREFIX = "pch_overlay_"
#: Smallest drawn box edge (metres): Filament rejects zero-extent geometry; labels keep the true dimensions.
MIN_BOX_M = 0.01
#: The task's given object: the cyan of the agent renders' outline
#: (``overlays.GIVEN_COLOR``), in the human view's highlight and in the ground-truth overlay. It is an input shown to
#: the agent, not ground truth, so it is never drawn in the GT green.
GIVEN_RGB8: tuple[int, int, int] = (0, 230, 255)
GIVEN_RGB: tuple[float, float, float] = tuple(c / 255.0 for c in GIVEN_RGB8)  # type: ignore[assignment]
#: Legend text of the given object and of the observer marker.
GIVEN_LEGEND = "given (input shown to the agent; cyan outline in its views)"
OBSERVER_RGB8: tuple[int, int, int] = (0, 150, 190)
OBSERVER_RGB: tuple[float, float, float] = tuple(c / 255.0 for c in OBSERVER_RGB8)  # type: ignore[assignment]
OBSERVER_LEGEND = "observer (pose given with the task; eye 1.6 m above the floor)"
OBSERVER_GEOMETRY = "pch_observer"


@dataclass(frozen=True)
class VizFlags:
    """GUI visualisation toggles: ``glyph`` (camera glyph + label), ``frustum`` (frustum + eye-target dash),
    ``crop`` (agent crop box), ``trail`` (faded glyphs of earlier renders, clickable), ``highlight`` (selection
    colours in the live view, with a legend), ``path`` (the camera path curve)."""

    glyph: bool = True
    frustum: bool = True
    crop: bool = True
    trail: bool = False
    highlight: bool = True
    path: bool = True
    #: The observer of a situated run: a cone at the eye, pointing along the yaw.
    observer: bool = True


def line_set(segments: np.ndarray, rgb: Sequence[float]) -> Any:
    """``open3d.geometry.LineSet`` of float[S,2,3] segments in one colour (RGB floats)."""
    import open3d as o3d

    seg = np.asarray(segments, dtype=np.float64).reshape(-1, 2, 3)
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(seg.reshape(-1, 3))
    ls.lines = o3d.utility.Vector2iVector(np.arange(2 * len(seg)).reshape(-1, 2))
    ls.colors = o3d.utility.Vector3dVector(np.tile(np.asarray(rgb, dtype=np.float64), (len(seg), 1)))
    return ls


def polyline_set(xyz: np.ndarray, rgb: np.ndarray) -> Any:
    """``open3d.geometry.LineSet`` through float[N,3] points in order; each line gets the mean colour of its two
    vertices (float[N,3] RGB in [0, 1])."""
    import open3d as o3d

    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    rgb = np.asarray(rgb, dtype=np.float64).reshape(-1, 3)
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(xyz)
    n = max(0, len(xyz) - 1)
    ls.lines = o3d.utility.Vector2iVector(np.stack([np.arange(n), np.arange(1, n + 1)], axis=1).astype(np.int32))
    ls.colors = o3d.utility.Vector3dVector(0.5 * (rgb[:-1] + rgb[1:]) if n else np.zeros((0, 3)))
    return ls


def line_material(width: float = 2.0) -> Any:
    """Unlit line material of ``width`` pixels."""
    import open3d.visualization.rendering as R

    m = R.MaterialRecord()
    m.shader = "unlitLine"
    m.line_width = float(width)
    return m


def unlit_material(point_size: float = 3.0) -> Any:
    """Unlit material (meshes and points keep their vertex colours)."""
    import open3d.visualization.rendering as R

    m = R.MaterialRecord()
    m.shader = "defaultUnlit"
    m.point_size = float(point_size)
    return m


def glyph_mesh(g: ac.Glyph, rgb: Sequence[float]) -> Any:
    """Solid ``TriangleMesh`` of the glyph body box and lens cone (vertex-coloured)."""
    import open3d as o3d

    b = g.body  # index = sx*4 + sy*2 + sz, over (right, up, back)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = [t for q in quads for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))]
    verts = list(b)
    k = len(g.cone_base)
    apex = len(verts)
    verts.append(g.cone_apex)
    verts += list(g.cone_base)
    tris += [(apex, apex + 1 + i, apex + 1 + (i + 1) % k) for i in range(k)]
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(verts)),
                                     o3d.utility.Vector3iVector(np.asarray(tris + [t[::-1] for t in tris])))
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.tile(np.asarray(rgb, dtype=np.float64), (len(verts), 1)))
    return mesh


@dataclass
class Label:
    """A 3D text label request (``SceneWidget.add_3d_label``): position, text, RGB floats."""

    pos: np.ndarray
    text: str
    rgb: tuple[float, float, float]


@dataclass
class AgentLayer:
    """The agent-camera layer of the human viewer. :meth:`update` replaces its geometries in a GUI scene and
    returns the 3D labels to show; :meth:`clear` removes them. Owns only geometries named ``pch_agent_*``."""

    names: list[str] = field(default_factory=list)

    def clear(self, scene: Any) -> None:
        """Remove every geometry this layer added."""
        for n in self.names:
            if scene.has_geometry(n):
                scene.remove_geometry(n)
        self.names = []

    def _add(self, scene: Any, name: str, geom: Any, mat: Any) -> None:
        full = AGENT_PREFIX + name
        if scene.has_geometry(full):
            scene.remove_geometry(full)
        scene.add_geometry(full, geom, mat)
        self.names.append(full)

    def _remove(self, scene: Any, name: str) -> None:
        full = AGENT_PREFIX + name
        if scene.has_geometry(full):
            scene.remove_geometry(full)
        if full in self.names:
            self.names.remove(full)

    def update_glyph(self, scene: Any, *, camera: dict[str, Any] | None, label: str, flags: VizFlags,
                     scene_diag: float, view_cam: Camera | None = None, hidden: bool = False) -> list[Label]:
        """Replace only the glyph, frustum and eye-target dash (the animated part) for ``camera``
        (a Camera dict: the animator's current pose). Returns the glyph label to show."""
        for n in ("glyph_body", "glyph_wire", "frustum", "dash"):
            self._remove(scene, n)
        if hidden or camera is None:
            return []
        cam = Camera.from_dict(camera)
        size = ac.glyph_size(scene_diag, cam.eye, view_cam)
        labels: list[Label] = []
        if flags.glyph:
            g = ac.glyph(cam, size)
            self._add(scene, "glyph_body", glyph_mesh(g, ac.GLYPH_RGB), unlit_material())
            self._add(scene, "glyph_wire", line_set(g.segments(), (0.25, 0.0, 0.25)), line_material(2.0))
            labels.append(Label(g.label_pos, label, ac.GLYPH_RGB))
        if flags.frustum:
            f = ac.frustum(cam)
            self._add(scene, "frustum", line_set(f.segments, ac.GLYPH_RGB), line_material(1.5))
            self._add(scene, "dash", line_set(f.dash, ac.GLYPH_RGB), line_material(1.5))
        return labels

    def update(self, scene: Any, *, camera: dict[str, Any] | None, crop: dict[str, Any] | None, label: str,
               trail: Sequence[tuple[str, dict[str, Any]]], flags: VizFlags, scene_diag: float,
               view_cam: Camera | None = None, hidden: bool = False, path: Sequence[dict[str, Any]] = (),
               finish: dict[str, Any] | None = None, background: Sequence[float] = HUMAN_BG[:3]) -> list[Label]:
        """Draw the glyph/frustum/dash for the agent ``camera`` (a Camera dict: the animated pose, or the latest
        ``view_changed``), the ``crop`` box, the ``trail`` (``(render_id, camera dict)`` of earlier renders: faded
        clickable glyphs), the camera ``path`` curve through the given poses (viridis along time, fading toward
        ``background``) and, once the run is over, the END marker at the ``finish`` pose. ``view_cam``
        (the human camera) enforces the glyph's minimum on-screen size. ``hidden`` (Agent view mode) draws nothing.
        Returns the labels to add."""
        self.clear(scene)
        labels: list[Label] = []
        if hidden:
            return labels
        labels += self.update_glyph(scene, camera=camera, label=label, flags=flags, scene_diag=scene_diag,
                                    view_cam=view_cam)
        if flags.crop and crop is not None:
            self._add(scene, "crop", line_set(ac.box_segments(crop), CROP_RGB), line_material(2.0))
        if flags.trail:
            for i, (rid, cdict) in enumerate(trail):
                cam = Camera.from_dict(cdict)
                g = ac.glyph(cam, 0.6 * ac.glyph_size(scene_diag, cam.eye, view_cam))
                self._add(scene, f"trail_{i}", line_set(g.segments(), ac.TRAIL_RGB), line_material(1.0))
        if flags.path and len(path) >= 2:
            from pcharness.gui import spline

            eyes, dirs = spline.camera_path_inputs(path)
            sp = spline.sample_path(eyes, dirs, background=tuple(background)[:3])
            if len(sp.xyz) >= 2:
                self._add(scene, "path", polyline_set(sp.xyz, sp.rgb), line_material(3.0))
        if finish is not None:
            import open3d as o3d

            eye = np.asarray(finish["eye"], dtype=np.float64)
            r = 0.6 * ac.glyph_size(scene_diag, eye, view_cam)
            ball = o3d.geometry.TriangleMesh.create_sphere(radius=r)
            ball.translate(eye)
            ball.paint_uniform_color(list(END_RGB))
            self._add(scene, "end", ball, unlit_material())
            labels.append(Label(eye + np.array([0.0, 0.0, 1.6 * r]), "END", LABEL_DARK))
        return labels


@dataclass
class OverlayLayer:
    """Outcome and ground-truth overlays of the human viewer: highlighted point sets drawn over
    the scene cloud (bigger points) and labelled boxes. Owns only geometries named ``pch_overlay_<group>_*``, so
    the grounding (red) and GT (green) groups can be shown and cleared independently."""

    names: dict[str, list[str]] = field(default_factory=dict)

    def clear(self, scene: Any, group: str) -> None:
        """Remove every geometry of ``group``."""
        for n in self.names.pop(group, []):
            if scene.has_geometry(n):
                scene.remove_geometry(n)

    def show(self, scene: Any, group: str, xyz: np.ndarray, point_ids: Sequence[np.ndarray], rgb: Sequence[float],
             boxes: Sequence[tuple[str, dict[str, list[float]]]], point_size: float = 4.0) -> list[Label]:
        """Replace ``group``: the union of ``point_ids`` (canonical IDs into ``xyz``, the displayed geometry) as
        ``rgb`` points of ``point_size`` px, plus each ``(caption, box)`` as a wireframe with a label giving the
        caption and the box dimensions. Returns the labels to add."""
        import open3d as o3d

        self.clear(scene, group)
        names = self.names.setdefault(group, [])
        labels: list[Label] = []
        xyz = np.asarray(xyz, dtype=np.float64)
        ids = [np.asarray(a, dtype=np.int64) for a in point_ids if len(a)]
        if ids:
            u = np.unique(np.concatenate(ids))
            u = u[(u >= 0) & (u < len(xyz))]
            if u.size:
                pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz[u]))
                pc.paint_uniform_color(list(rgb))
                name = f"{OVERLAY_PREFIX}{group}_points"
                scene.add_geometry(name, pc, unlit_material(point_size))
                names.append(name)
        for i, (caption, box) in enumerate(boxes):
            name = f"{OVERLAY_PREFIX}{group}_box_{i}"
            lo, hi = np.asarray(box["min"], float), np.asarray(box["max"], float)
            d = hi - lo
            pad = np.maximum(0.0, MIN_BOX_M - d) / 2.0   # a degenerate box (one point, a plane) is drawn >= 1 cm
            shown = {"min": (lo - pad).tolist(), "max": (hi + pad).tolist()}
            scene.add_geometry(name, line_set(ac.box_segments(shown), rgb), line_material(2.5))
            names.append(name)
            labels.append(Label(np.array([lo[0], lo[1], hi[2]]),
                                f"{caption} {d[0]:.2f} x {d[1]:.2f} x {d[2]:.2f} m", tuple(rgb)))
        return labels


def selection_legend(selections: Sequence[tuple[str, str, int]], given: str | None = None
                     ) -> list[tuple[str, str, tuple[int, int, int]]]:
    """``[(handle, name, colour)]`` for ``(handle, name, n_active)`` rows, colours from :data:`SELECTION_COLORS` in
    order. ``given``: the handle of the task's given object: drawn in the agent views'
    cyan (:data:`GIVEN_RGB8`) and named as an input, so the human view matches what the agent saw."""
    out, k = [], 0
    for h, name, _ in selections:
        if given is not None and str(h) == str(given):
            out.append((h, name, GIVEN_RGB8))   # legend_rows explains the colour
            continue
        out.append((h, name, SELECTION_COLORS[k % len(SELECTION_COLORS)]))
        k += 1
    return out


#: Most legend rows shown over the viewer (a further row says how many more there are).
LEGEND_MAX_ROWS = 5


def legend_rows(legend: Sequence[tuple[str, str, Sequence[int]]],
                max_rows: int = LEGEND_MAX_ROWS) -> list[tuple[str, tuple[int, int, int] | None]]:
    """Human-readable rows of the highlight legend: ``[(text, swatch uint8 RGB or None)]``, e.g.
    ``("obj:1 'board'", (255, 140, 0))``; an unnamed handle is just its handle. Beyond ``max_rows`` entries a last row
    ``("+N more", None)``. Empty legend -> ``[]`` (the overlay is then hidden)."""
    rows: list[tuple[str, tuple[int, int, int] | None]] = []
    for h, name, col in list(legend)[:max_rows]:
        rgb = tuple(int(c) for c in col)[:3]
        text = f"{h} '{name}'" if name else str(h)
        if rgb == GIVEN_RGB8:   # the task's given object: same cyan as the agent views' outline
            text += f" = {GIVEN_LEGEND}"
        rows.append((text, rgb))
    if len(legend) > max_rows:
        rows.append((f"+{len(legend) - max_rows} more", None))
    return rows


def scene_rows(state: Any) -> list[tuple[str, str, int]]:
    """``(handle, name, n_active)`` of every selection and object in a ``SceneState``, in handle order."""
    act = np.asarray(state.active, dtype=bool)
    rows = []
    for table in (state.selections, state.objects):
        for h, s in sorted(table.items(), key=lambda kv: (kv[0].kind, kv[0].n)):
            ids = np.asarray(s.ids, dtype=np.int64)
            rows.append((str(h), str(getattr(s, "name", "")), int(act[ids].sum()) if ids.size else 0))
    return rows


def scene_colours(state: Any, highlight: bool, color_mode: str = "rgb",
                  members: Sequence[tuple[str, str, np.ndarray]] | None = None, given: str | None = None,
                  ) -> tuple[np.ndarray, np.ndarray, list[tuple[str, str, tuple[int, int, int]]]]:
    """``(point_ids, colours uint8[M,3], legend)`` of the live human view: active points in ``color_mode``; with
    ``highlight`` each selection/object blended with its legend colour (later handles drawn over earlier ones).
    ``members``: ``[(handle, name, point IDs)]`` to highlight instead of the state's own tables (a replay step,
    :func:`pcharness.gui.viewmodel.replay_selections`). ``given``: the given object's handle (cyan, see
    :func:`selection_legend`)."""
    pid = np.flatnonzero(np.asarray(state.active, dtype=bool)).astype(np.int64)
    colours, _ = point_colors(state, pid, color_mode)
    colours = colours.astype(np.float64)
    if members is not None:
        ids_of = {str(h): np.asarray(ids, dtype=np.int64) for h, _, ids in members}
        rows = [(str(h), str(name), len(ids)) for h, name, ids in members]
    else:
        tables = {**{str(h): s for h, s in state.selections.items()}, **{str(h): s for h, s in state.objects.items()}}
        ids_of = {h: np.asarray(t.ids, dtype=np.int64) for h, t in tables.items()}
        rows = scene_rows(state)
    if given is None:   # the engine names the given selection "given: <label>"
        given = next((h for h, name, _ in rows if str(name).startswith("given: ")), None)
    legend = selection_legend(rows, given) if highlight else []
    if highlight and legend:
        pos = np.full(len(state.xyz), -1, dtype=np.int64)
        pos[pid] = np.arange(len(pid))
        for h, _, col in legend:
            ids = ids_of[h]
            ids = ids[(ids >= 0) & (ids < len(pos))]
            j = pos[ids]
            j = j[j >= 0]
            colours[j] = colours[j] * (1 - SELECTION_ALPHA) + np.asarray(col, dtype=np.float64) * SELECTION_ALPHA
    return pid, np.round(colours).astype(np.uint8), legend


def show_scene(scene: Any, state: Any, highlight: bool, point_size: float = 2.0,
               members: Sequence[tuple[str, str, np.ndarray]] | None = None,
               given: str | None = None) -> list[tuple[str, str, tuple]]:
    """Replace the live scene cloud in a GUI scene; returns the legend (``members``, ``given``: see
    :func:`scene_colours`)."""
    import open3d as o3d

    pid, colours, legend = scene_colours(state, highlight, members=members, given=given)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(state.xyz, dtype=np.float64)[pid]))
    pc.colors = o3d.utility.Vector3dVector(colours.astype(np.float64) / 255.0)
    if scene.has_geometry(SCENE_GEOMETRY):
        scene.remove_geometry(SCENE_GEOMETRY)
    scene.add_geometry(SCENE_GEOMETRY, pc, unlit_material(point_size))
    return legend


def set_point_size(scene: Any, point_size: float) -> None:
    """Change the human viewer's scene-cloud point size (pixels; the +/- keys). GUI scene only."""
    if scene.has_geometry(SCENE_GEOMETRY):
        scene.modify_geometry_material(SCENE_GEOMETRY, unlit_material(point_size))


@dataclass(frozen=True)
class ObserverMarker:
    """The observer of a situated run in the human view: ``eye`` (world metres), the horizontal unit
    ``direction`` of the yaw (degrees from +X toward +Y, the §C ego convention), the cone ``apex`` ahead of the eye,
    ``floor`` (the point on the floor under the eye) and ``size`` (cone length, metres). ``exact`` is True when the
    eye came from the run's own ``view.ego`` result, False for the GUI's own floor estimate."""

    eye: tuple[float, float, float]
    direction: tuple[float, float, float]
    apex: tuple[float, float, float]
    floor: tuple[float, float, float]
    size: float
    exact: bool

    def segments(self) -> np.ndarray:
        """float[2,2,3]: the stand (floor to eye) and the gaze line (eye to apex)."""
        return np.asarray([[self.floor, self.eye], [self.eye, self.apex]], dtype=np.float64)


def observer_marker(position: Sequence[float], yaw_deg: float, eye_z: float, *, floor_z: float | None = None,
                    size: float = 0.35, exact: bool = False) -> ObserverMarker:
    """The marker geometry for a pose at ``position`` (x, y used; z ignored as in ``view.ego``), facing ``yaw_deg``,
    with the eye at height ``eye_z`` (``floor + EGO_EYE_HEIGHT_M``)."""
    import math

    x, y = float(position[0]), float(position[1])
    yaw = math.radians(float(yaw_deg))
    d = (math.cos(yaw), math.sin(yaw), 0.0)
    eye = (x, y, float(eye_z))
    apex = (x + size * d[0], y + size * d[1], float(eye_z))
    fz = float(floor_z) if floor_z is not None else float(eye_z) - 1.6
    return ObserverMarker(eye, d, apex, (x, y, fz), float(size), bool(exact))


def ego_eye_z(state: Any, x: float, y: float, seed: int = 0) -> tuple[float, float]:
    """``(eye z, floor z)`` the way ``view.ego`` places the observer: the ``measure.height``
    ``floor_fit`` plane under ``(x, y)``, else the 2nd percentile of the active points' z within 1.5 m, plus
    ``EGO_EYE_HEIGHT_M``. Runs the tools' own :func:`pcharness.tools.view.ego_floor_z` on the displayed state (plane
    proposals: call it on a helper thread). Display only: nothing is registered or committed."""
    from types import SimpleNamespace

    from pcharness.runtime.task_inputs import EGO_EYE_HEIGHT_M
    from pcharness.tools.view import ego_floor_z

    ctx = SimpleNamespace(state=state)
    env = SimpleNamespace(seed=int(seed), disk_cache=lambda: None)
    fz, _ = ego_floor_z(ctx, env, float(x), float(y))
    return fz + EGO_EYE_HEIGHT_M, fz


def observer_mesh(marker: ObserverMarker, rgb: Sequence[float] = OBSERVER_RGB) -> Any:
    """``TriangleMesh`` of the observer: a cone (base at the eye, tip along the gaze) and a small ball at the eye."""
    import open3d as o3d

    r = 0.35 * marker.size
    cone = o3d.geometry.TriangleMesh.create_cone(radius=r, height=marker.size, resolution=16)
    # Open3D's cone: base at z=0, tip at z=height; rotate +Z onto the gaze direction, then move the base to the eye
    z = np.array([0.0, 0.0, 1.0])
    d = np.asarray(marker.direction, dtype=np.float64)
    v = np.cross(z, d)
    c = float(np.dot(z, d))
    if np.linalg.norm(v) < 1e-12:
        rot = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        rot = np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))
    cone.rotate(rot, center=(0.0, 0.0, 0.0))
    cone.translate(np.asarray(marker.eye, dtype=np.float64))
    ball = o3d.geometry.TriangleMesh.create_sphere(radius=0.6 * r)
    ball.translate(np.asarray(marker.eye, dtype=np.float64))
    mesh = cone + ball
    mesh.paint_uniform_color(list(rgb))
    return mesh


def trail_pairs(model: Any, exclude_latest: bool = True) -> list[tuple[str, dict[str, Any]]]:
    """``(render_id, camera dict)`` of the model's render trail (the latest pose excluded: the live glyph shows it)."""
    t = list(model.trail)
    if exclude_latest and t:
        t = t[:-1]
    return [(e.render_id, e.camera) for e in t]


__all__ = ["AGENT_PREFIX", "AgentLayer", "CROP_RGB", "END_RGB", "GIVEN_LEGEND", "GIVEN_RGB", "GIVEN_RGB8",
           "GROUND_RGB", "GT_RGB", "HUMAN_BG", "LABEL_DARK", "LEGEND_MAX_ROWS", "Label", "OBSERVER_GEOMETRY",
           "OBSERVER_LEGEND", "OBSERVER_RGB", "OBSERVER_RGB8", "OVERLAY_PREFIX", "ObserverMarker", "OverlayLayer",
           "SCENE_GEOMETRY", "SELECTION_COLORS", "VizFlags", "ego_eye_z", "observer_marker", "observer_mesh",
           "glyph_mesh", "legend_rows", "line_material", "line_set", "polyline_set", "scene_colours",
           "scene_rows", "selection_legend", "set_point_size", "show_scene", "trail_pairs", "unlit_material"]
