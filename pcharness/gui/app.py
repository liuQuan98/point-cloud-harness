"""The Open3D GUI window: a 3D viewer of the live scene on the left, the agent workspace on the right.

This is the thin ``open3d.visualization.gui`` layer over the headless pieces, all of which are unit
tested without a display: :mod:`.viewmodel` (cards, chat, controls, agent view), :mod:`.controller` (engine, agent,
worker thread), :mod:`.hints` (Ctrl+click), :mod:`.agent_camera`/:mod:`.viz` (glyph, frustum, trail),
:mod:`.locked3d` (locked-3D agent view). Open3D's GUI modules are imported only inside :func:`run_app` /
:class:`GuiApp`, so importing this module (and ``pch --help``) needs no display.

Threading: ``gui.Application`` runs on the main thread. The controller runs the agent and engine on a worker thread
and posts every engine event to the main thread with ``post_to_main_thread``; Ctrl+click snapshots and the
locked-3D cutaway are computed on short helper threads and posted back. Nothing here blocks on a model request.

Isolation: the glyph, frustum, trail, crop box, hint marker, banner and locked-3D cloud live only in this window's
``Open3DScene``. The engine's store, renderer and observations are never touched from here (only the controller's
documented calls: run/step/pause/resume/cancel/decide/send/manual).
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from pcharness.gui import agent_camera as ac
from pcharness.gui.animate import GlyphAnimator
from pcharness.gui.controller import GuiConfig, SessionController
from pcharness.gui.hints import PendingHint, StaleHintError, camera_from_o3d, pick_hint, snapshot_human_view
from pcharness.gui.locked3d import (LOCKED_GEOMETRY, LockedViewSync, MembershipResolver, cutaway_keep,
                                    locked3d_params, mark_anchors, show_locked3d, stored_cutaway_hidden)
from pcharness.gui.outcome import build_outcome, family_of
from pcharness.gui.narrate import plain_card, plain_text
from pcharness.gui.viewmodel import (AgentViewMode, PointSize, ReplayModel, ascii_text, controls_for, fit_line,
                                     header_lines, panel_sections, replay_selections, wrap)
from pcharness.gui.viz import (GROUND_RGB, GT_RGB, HUMAN_BG, LABEL_DARK, LEGEND_MAX_ROWS, OBSERVER_GEOMETRY,
                               OBSERVER_LEGEND, OBSERVER_RGB8, SCENE_GEOMETRY, AgentLayer, OverlayLayer, VizFlags,
                               ego_eye_z,
                               legend_rows, observer_marker, observer_mesh, set_point_size, show_scene, trail_pairs,
                               unlit_material)

PANEL_EM = 34          # right panel width in em
THUMB_W, THUMB_H = 192, 143
HINT_GEOMETRY = "pch_hint_point"
PICK_GEOMETRY = "pch_agent_pick_"   # + index: the agent's select.pick hits (red spheres)
PICK_RGB = (1.0, 0.0, 0.0)
EFFORTS = ("low", "medium", "high", "xhigh")
#: Glyph animation tick rate (Hz) of the timer thread.
ANIM_HZ = 40.0
#: Characters per line of wrapped panel text (normal / large font).
WRAP_N, WRAP_BIG = 62, 40


def display_problem() -> str | None:
    """Why a GUI window cannot open here (None if it probably can). Open3D exits the process when GLFW finds no
    display, so ``pch gui`` checks first: on Linux a ``DISPLAY`` or ``WAYLAND_DISPLAY`` is required."""
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return ("no display: set DISPLAY (X11) or WAYLAND_DISPLAY; the GUI cannot run in a headless session "
                "(use pch run / pch replay there)")
    return None


#: Plain neutral grey (sRGB uint8) of the letterbox margins around the agent view (exact and locked 3D).
MATTE_RGB = (58, 58, 58)
#: Background (RGBA) of the text overlays drawn over the 3D view (banner, legend): light and slightly see-through.
#: Open3D draws every top-level widget in its own ImGui window with the theme's dark background unless the widget
#: has a background colour of its own, so each overlay sets this one.
OVERLAY_BG = (1.0, 1.0, 1.0, 0.85)
#: Tooltip of the "Verbose" checkbox.
VERBOSE_TIP = ("ON: the full workspace panel (run details, settings, raw step data, chat). OFF: only the task, the "
               "controls, the steps in plain words, the answer, ground truth, the message box and playback.")
#: Tooltip of the "Follow latest" checkbox.
FOLLOW_TIP = ("ON: the timeline and the agent view jump to each new step as the agent works. Clicking an older step "
              "turns this OFF so you can look at it; tick it again to jump back to the newest step.")


def panel_chars(panel_w: float, em: float) -> int:
    """Characters that fit on one line of the right panel ``panel_w`` pixels wide (font size ``em`` pixels): its
    margins and scroll bar take about 2.5 em, and an average character of the GUI font about 0.55 em."""
    return max(24, int((float(panel_w) - 2.5 * em) / (0.55 * em)))


def letterbox(area: tuple[int, int, int, int], w: int = 640, h: int = 478) -> tuple[int, int, int, int]:
    """``(x, y, width, height)`` in pixels of the largest ``w:h`` rectangle centred in ``area`` = ``(x, y, width,
    height)``: aspect-preserving scale-to-fit, non-integer scales allowed (the agent view fills the 3D
    viewport, so switching between third-person and agent view keeps the on-screen size). The rectangle touches
    both sides of the limiting dimension exactly; the other dimension is rounded to the nearest pixel."""
    ax, ay, aw, ah = (int(v) for v in area)
    aw, ah = max(1, aw), max(1, ah)
    if aw * h <= ah * w:            # width-limited (tall area): full width, margins top and bottom
        sw, sh = aw, max(1, min(ah, int(round(aw * h / w))))
    else:                           # height-limited (wide area): full height, margins left and right
        sw, sh = max(1, min(aw, int(round(ah * w / h)))), ah
    return ax + (aw - sw) // 2, ay + (ah - sh) // 2, sw, sh


def agent_view_layout(area: tuple[int, int, int, int], w: int = 640,
                      h: int = 478) -> tuple[tuple[int, int, int, int], list[tuple[int, int, int, int]]]:
    """``(image rect, margin rects)`` of the agent view in the 3D viewport ``area`` (all ``(x, y, width, height)``
    pixels). The image rect is :func:`letterbox`; the margins (0 or 2 rects, left/right or top/bottom) are exactly
    the rest of ``area``, so image + margins tile the viewport with no gap and no overlap. The margins are drawn
    in the plain :data:`MATTE_RGB` (never the live 3D scene)."""
    ax, ay, aw, ah = (int(v) for v in area)
    x, y, sw, sh = letterbox(area, w, h)
    margins: list[tuple[int, int, int, int]] = []
    if sw < aw:
        margins += [(ax, ay, x - ax, ah), (x + sw, ay, ax + aw - (x + sw), ah)]
    elif sh < ah:
        margins += [(ax, ay, aw, y - ay), (ax, y + sh, aw, ay + ah - (y + sh))]
    return (x, y, sw, sh), [m for m in margins if m[2] > 0 and m[3] > 0]


def thumbnail(path: Path, size: tuple[int, int] = (THUMB_W, THUMB_H)) -> np.ndarray:
    """uint8[h,w,3] downscaled copy of a render PNG for a timeline card (the render file is untouched)."""
    from PIL import Image

    with Image.open(path) as im:
        return np.ascontiguousarray(np.asarray(im.convert("RGB").resize(size, Image.BILINEAR), dtype=np.uint8))


class GuiApp:
    """The window. ``cfg``: session settings; ``replay``: a run dir to play back instead of a live session.
    ``gui``/``rendering``/``o3d`` and ``post`` can be injected (tests run it against stand-ins)."""

    def __init__(self, cfg: GuiConfig, replay: str | None = None, *, gui: Any = None, rendering: Any = None,
                 o3d: Any = None, post: Any = None, scene: Any = None, store: Any = None,
                 task_file: str | None = None, private_dir: str | None = None,
                 anim_thread: bool | None = None, clock: Any = None) -> None:
        injected = gui is not None
        if gui is None:
            import open3d.visualization.gui as gui
        if rendering is None:
            import open3d.visualization.rendering as rendering
        if o3d is None:
            import open3d as o3d
        self.gui, self.rendering, self.o3d = gui, rendering, o3d
        self.cfg = cfg
        self.task_file = task_file
        self.private_dir = private_dir
        self.av = AgentViewMode()
        self.flags = VizFlags()
        self.layer = AgentLayer()
        self.overlays = OverlayLayer()
        self.psize = PointSize()
        self.animator = GlyphAnimator()
        self.clock = clock or time.monotonic
        self.labels: list[Any] = []
        self.glyph_labels: list[Any] = []
        self.overlay_labels: dict[str, list[Any]] = {}
        self.pending_hint: PendingHint | None = None
        self.status = ""
        self.truth: Any = None          # TruthView (display only; never handed to the controller or engine)
        self.verdict: dict[str, Any] | None = None
        self._truth_loading = False
        self._verdict_for: Any = None
        self._outcome_for: Any = None
        self._anim_model: Any = None
        self._anim_fed = 0
        self._anim_pose: Any = None
        self._anim_pending = False
        self._closed = False
        self._last: dict[str, Any] = {"events": -1, "scene": -1, "cards": None, "chat": None, "viz": None}
        self._press: tuple[float, float] | None = None
        self.lock_sync = LockedViewSync()
        self._syncing = False
        self.verbose = True            # the "Verbose" toggle
        self._n_pick_geoms = 0         # red agent-pick spheres currently in the scene
        self._review = False           # True while a finished live run is played back (step back / forward)
        self._sel_key: Any = None      # replay: the selections highlighted at the step shown
        self._line_chars = 56          # characters per timeline line / detail line (set from the panel width)
        self._saved_cor: Any = None
        self._agent_wh: tuple[int, int] = (640, 478)
        self._thumb_paths: list[tuple[str, str] | None] = [None, None]
        self._locked_for: tuple | None = None
        self._cam_sig: Any = None
        self._dirty = False
        self.observer: Any = None        # the observer marker drawn (viz.ObserverMarker), situated runs only
        self._observer_key: Any = None
        self._observer_sync = False      # tests: compute the floor estimate on the calling thread
        self._legend_base: list = []

        self.fonts = self._add_fonts()
        self.window = gui.Application.instance.create_window(f"pch gui - {cfg.scene}", 1600, 960)
        self.post = post or (lambda fn: gui.Application.instance.post_to_main_thread(self.window, fn))
        self.replay = ReplayModel(replay) if replay else None
        self.scene_warning: str | None = None  # replay: the scene does not reproduce the recorded geometry
        # replay of a Mask3D run: usage, the mask file if on this machine (pack or local cache), status line
        self.mask3d_usage, self.mask3d_masks, self.mask3d_note = self._mask3d_replay()
        if self.replay is not None and not (self.task_file and self.private_dir) and self._evaluator():
            self._find_manifests()
        self.controller = None if self.replay else SessionController(cfg, self.post, on_change=self._mark_dirty)
        self.store = store if store is not None else self._load_store()
        self._build(scene)
        self._show_scene_cloud()
        self._refresh()
        if self.mask3d_note:
            print(f"pch gui: {self.mask3d_note}", file=sys.stderr)
            self._set_status(self.mask3d_note)
        if self.scene_warning:
            print(f"pch gui: {self.scene_warning}", file=sys.stderr)
            self._set_status(self.scene_warning)
        notice = self.controller.live_notice() if self.controller else None
        if notice:
            print(f"pch gui: {notice}", file=sys.stderr)
            self._set_status(notice)
        if anim_thread if anim_thread is not None else not injected:
            threading.Thread(target=self._anim_timer, name="pch-gui-anim", daemon=True).start()

    def _add_fonts(self) -> dict[str, Any]:
        """Large fonts for the task header, outcome banner and answer (must be added before the window exists).
        Falls back to the default font when the platform refuses."""
        gui = self.gui
        out: dict[str, Any] = {"big": None, "huge": None}
        try:
            app = gui.Application.instance
            for key, pt in (("big", 18), ("huge", 26)):
                out[key] = app.add_font(gui.FontDescription(typeface=gui.FontDescription.SANS_SERIF,
                                                            style=gui.FontStyle.BOLD, point_size=pt))
        except Exception:  # noqa: BLE001
            pass
        return out

    def _font(self, widget: Any, key: str) -> None:
        if self.fonts.get(key) is not None:
            widget.font_id = self.fonts[key]

    # ------------------------------------------------------------------------------------------ setup
    def _load_store(self) -> Any:
        """The scene store: the dataset scene by id; in replay the run's initial state rebuilt from it
        (``run.json`` ``scene.initial_transform`` applied, fingerprint checked; a mismatch
        sets :attr:`scene_warning`)."""
        scene = self.cfg.scene
        if (not scene or scene == "auto") and self.replay is not None:
            scene = (self.replay.manifest.get("scene") or {}).get("scene_id") or ""
        try:
            if scene == "fake":
                from pcharness.testing.fakes import FakeScene, FakeStore

                return FakeStore(FakeScene(seed=0))
            from pcharness.cli.session import load_store

            store = load_store(scene, self.cfg.voxel_m)
        except Exception as e:  # noqa: BLE001  (replay without the dataset still shows images and cameras)
            print(f"pch gui: could not load scene {scene!r}: {e}; showing agent images and cameras only",
                  file=sys.stderr)
            return None
        if self.replay is None:
            return store
        from pcharness.scene import SceneStore
        from pcharness.scene.transform import reconstruct_initial

        recorded = next((ev.payload.get("geometry_fingerprint") for ev in self.replay.events
                         if getattr(ev.type, "value", ev.type) == "run_started"), None)
        rebuilt, self.scene_warning = reconstruct_initial(store.scene, self.replay.manifest, recorded)
        return store if rebuilt is store.scene else SceneStore(rebuilt, seed=store.seed)

    def _mask3d_replay(self) -> tuple[Any, Any, str | None]:
        """``(usage, masks, note)`` of a replayed Mask3D run (all None otherwise). The GUI never runs Mask3D: the
        masks come from the replay pack (``<pack>/mask3d/...``) or the local cache, checked against the run's
        recorded digest; without them the replay still works (proposal sets come from the run's artifacts) and the
        note says the masks are not available."""
        if self.replay is None:
            return None, None, None
        from pcharness.segment.mask3d_runs import find_run_masks, replay_note, run_usage

        usage = run_usage(self.replay.root)
        if usage is None:
            return None, None, None
        masks, where = find_run_masks(self.replay.root, usage)
        return usage, masks, replay_note(usage, masks, where)

    def _find_manifests(self) -> None:
        """Replay without ``--task-file/--private``: locate the run's benchmark experiment (the nearest ancestor
        folder whose ``tasks.jsonl`` lists the task) so the ground-truth toggle works without flags."""
        from pcharness.gui.truth import find_manifests

        found = find_manifests(self._task_id(), self.replay.root if self.replay else None)
        if found is not None:
            self.task_file, self.private_dir = str(found[0]), str(found[1])

    def _task_id(self) -> str | None:
        """The evaluation task of the session: ``--task-id``, else (replay) ``run.json`` ``config.task_id``."""
        cfg = self.controller.cfg if getattr(self, "controller", None) is not None else self.cfg
        if cfg.task_id:
            return cfg.task_id
        if self.replay is not None:
            return (self.replay.manifest.get("config") or {}).get("task_id")
        return None

    @staticmethod
    def _evaluator() -> bool:
        """Whether the optional evaluator package is installed (without it the ground-truth toggle is hidden)."""
        from pcharness.gui.truth import evaluator_available

        return evaluator_available()

    def _gt_available(self) -> bool:
        return bool(self.task_file and self.private_dir and self._task_id()) and self._evaluator()

    def _make_scene(self) -> Any:
        return self.rendering.Open3DScene(self.window.renderer)

    def _build(self, scene: Any) -> None:
        gui = self.gui
        w = self.window
        em = w.theme.font_size
        self.em = em
        self.widget3d = gui.SceneWidget()
        self.widget3d.scene = scene if scene is not None else self._make_scene()
        self.widget3d.scene.set_background(list(HUMAN_BG))
        self.widget3d.set_on_mouse(self._on_mouse)
        self.widget3d.set_on_key(self._on_key)
        self.image = gui.ImageWidget()
        self.image.visible = False
        self.image.set_on_mouse(self._on_image_mouse)
        # the agent image fills its (exactly fitted) rectangle; the letterbox margins are plain grey mattes on top
        # of the viewport, so the live 3D scene never shows around the agent view
        self.image.ui_image.scaling = gui.UIImage.Scaling.ANY
        matte_col = gui.Color(*(c / 255.0 for c in MATTE_RGB))
        self.image.background_color = matte_col     # its ImGui window background, should any of it show
        matte = self.o3d.geometry.Image(np.full((8, 8, 3), MATTE_RGB, dtype=np.uint8))
        self.mattes = []
        for _ in range(2):
            mw = gui.ImageWidget(matte)
            mw.ui_image.scaling = gui.UIImage.Scaling.ANY
            mw.background_color = matte_col
            mw.visible = False
            self.mattes.append(mw)
        # text overlays over the 3D view: light background of their own (else Open3D's dark window background shows
        # as a dark box on the white viewer), sized to their text, and hidden whenever they have nothing to show
        self.banner = gui.Label("")
        self.banner.visible = False
        self.banner.text_color = gui.Color(0.50, 0.0, 0.50)   # dark magenta on the light background
        self.banner.background_color = gui.Color(*OVERLAY_BG)
        self.legend = gui.Vert(0.15 * em, gui.Margins(0.4 * em, 0.3 * em, 0.4 * em, 0.3 * em))
        self.legend.background_color = gui.Color(*OVERLAY_BG)
        self.legend.visible = False
        self.legend_rows: list[tuple[Any, Any, Any]] = []   # (row, swatch ImageWidget, Label)
        self._legend_shown: list[tuple[str, Any]] = []
        self._legend_swatch: list[Any] = []
        for _ in range(LEGEND_MAX_ROWS + 1):
            row = gui.Horiz(0.4 * em)
            sw = gui.ImageWidget(self.o3d.geometry.Image(np.full((12, 12, 3), 255, dtype=np.uint8)))
            lab = gui.Label("")
            lab.text_color = gui.Color(*LABEL_DARK)
            row.add_child(sw)
            row.add_child(lab)
            row.visible = False
            self.legend.add_child(row)
            self.legend_rows.append((row, sw, lab))
            self._legend_swatch.append(None)
        for x in (self.widget3d, self.image, *self.mattes, self.banner, self.legend):
            w.add_child(x)

        p = gui.Vert(0.25 * em, gui.Margins(0.5 * em, 0.5 * em, 0.5 * em, 0.5 * em))
        self.panel = gui.ScrollableVert(0.25 * em, gui.Margins(0, 0, 0, 0))
        self.panel.add_child(p)
        w.add_child(self.panel)

        # "Verbose" toggle at the top right
        vtrow = gui.Horiz(0.25 * em)
        vtrow.add_stretch()
        self.chk_verbose = gui.Checkbox("Verbose")
        self.chk_verbose.checked = True
        self.chk_verbose.tooltip = VERBOSE_TIP
        self.chk_verbose.set_on_checked(self._set_verbose)
        vtrow.add_child(self.chk_verbose)
        p.add_child(vtrow)

        # run header: the task question, always at the top
        self.lbl_task = gui.Label("")
        self._font(self.lbl_task, "big")
        self.lbl_task.text_color = gui.Color(1.0, 0.85, 0.35)
        self.lbl_taskinfo = gui.Label("")
        p.add_child(self.lbl_task)
        p.add_child(self.lbl_taskinfo)

        # controls and the playback bar sit right under the task header, above everything whose size changes
        # during a run or while scrubbing (outcome, ground truth, approval, timeline), so they never move.
        row = gui.Horiz(0.25 * em)
        self.btn = {}
        for name, fn in (("Run", self._run), ("Step", self._step), ("Pause", self._pause), ("Resume", self._resume),
                         ("Cancel", self._cancel)):
            b = gui.Button(name)
            b.set_on_clicked(fn)
            self.btn[name.lower()] = b
            row.add_child(b)
        p.add_child(row)

        # playback bar: step back / forward through a recorded or finished run, and a slider over the steps.
        # Display only: it rebuilds the panel from the run's events and never executes anything.
        self.play_box = gui.Vert(0.25 * em)
        self.lbl_play = gui.Label("Playback (display only)")
        rrow = gui.Horiz(0.25 * em)
        for key, name, d in (("step_back", "< Step back", -1), ("step_fwd", "Step forward >", 1)):
            b = gui.Button(name)
            b.set_on_clicked(lambda d=d: self._scrub_card(d))
            self.btn[key] = b
            rrow.add_child(b)
        self.lbl_step = gui.Label("")
        rrow.add_child(self.lbl_step)
        self.sld = gui.Slider(gui.Slider.INT)
        self.sld.set_on_value_changed(self._on_scrub)
        for x in (self.lbl_play, rrow, self.sld):
            self.play_box.add_child(x)
        self.play_box.visible = False
        p.add_child(self.play_box)

        # outcome panel: banner, the answer in large text, details, ground truth and verdict
        self.outcome_box = gui.Vert(0.25 * em)
        self.lbl_banner = gui.Label("")
        self._font(self.lbl_banner, "huge")
        self.lbl_headline = gui.Label("")
        self._font(self.lbl_headline, "big")
        self.lbl_outcome = gui.Label("")
        self.lbl_verdict = gui.Label("")
        self._font(self.lbl_verdict, "big")
        for x in (self.lbl_banner, self.lbl_headline, self.lbl_outcome, self.lbl_verdict):
            self.outcome_box.add_child(x)
        self.outcome_box.visible = False
        p.add_child(self.outcome_box)
        self.chk_gt = gui.Checkbox("Show ground truth")
        self.chk_gt.checked = False
        self.chk_gt.set_on_checked(self._toggle_gt)
        self.chk_gt.visible = self._gt_available()
        self.lbl_gt = gui.Label("")
        self.lbl_gt.text_color = gui.Color(0.3, 0.85, 0.4)
        self.lbl_gt.visible = False
        p.add_child(self.chk_gt)
        p.add_child(self.lbl_gt)

        self.lbl_title = gui.Label("")
        self.lbl_state = gui.Label("")
        self.lbl_budget = gui.Label("")
        for x in (self.lbl_title, self.lbl_state, self.lbl_budget):
            p.add_child(x)


        self.approval_box = gui.Vert(0.25 * em)
        self.lbl_approval_head = gui.Label("APPROVAL NEEDED")
        self._font(self.lbl_approval_head, "big")
        self.lbl_approval_head.text_color = gui.Color(1.0, 0.6, 0.1)
        self.lbl_approval = gui.Label("")
        self.lbl_approval.text_color = gui.Color(1.0, 0.75, 0.2)
        arow = gui.Horiz(0.25 * em)
        for name, val in (("Approve", True), ("Deny", False)):
            b = gui.Button(name)
            b.set_on_clicked(lambda v=val: self._decide(v))
            self.btn[name.lower()] = b
            arow.add_child(b)
        self.approval_details = gui.CollapsableVert("Details (raw request)", 0.25 * em, gui.Margins(em, 0, 0, 0))
        self.approval_details.set_is_open(False)
        self.lbl_approval_raw = gui.Label("")
        self.approval_details.add_child(self.lbl_approval_raw)
        for x in (self.lbl_approval_head, self.lbl_approval, arow, self.approval_details):
            self.approval_box.add_child(x)
        self.approval_box.visible = False
        p.add_child(self.approval_box)

        srow = gui.Horiz(0.25 * em)
        self.cmb_track = gui.Combobox()
        for t in ("T0", "T1", "T2"):
            self.cmb_track.add_item(t)
        self.cmb_track.selected_text = self.cfg.track
        self.cmb_track.set_on_selection_changed(lambda text, i: self._configure(track=text))
        self.chk_edit = gui.Checkbox("edit")
        self.chk_edit.checked = bool(self.cfg.edit)
        self.chk_edit.set_on_checked(lambda on: self._configure(edit=bool(on)))
        self.cmb_effort = gui.Combobox()
        for e in EFFORTS:
            self.cmb_effort.add_item(e)
        self.cmb_effort.selected_text = self.cfg.effort if self.cfg.effort in EFFORTS else "medium"
        self.cmb_effort.set_on_selection_changed(lambda text, i: self._configure(effort=text))
        self.btn["new"] = gui.Button("New run")
        self.btn["new"].set_on_clicked(self._new_run)
        self.lbl_track = gui.Label("track")
        self.lbl_effort = gui.Label("effort")
        for x in (self.lbl_track, self.cmb_track, self.chk_edit, self.lbl_effort, self.cmb_effort, self.btn["new"]):
            srow.add_child(x)
        p.add_child(srow)
        self.chk_ask = gui.Checkbox("Ask me before edits")
        self.chk_ask.checked = bool(self.cfg.ask_before_edits)
        self.chk_ask.set_on_checked(self._toggle_ask)
        p.add_child(self.chk_ask)

        vrow = gui.Horiz(0.25 * em)
        self.viz_row = vrow
        self.chk = {}
        for name in ("glyph", "frustum", "crop", "path", "trail", "highlight", "observer"):
            c = gui.Checkbox(name)
            c.checked = bool(getattr(self.flags, name))
            c.set_on_checked(lambda on, n=name: self._toggle_flag(n, on))
            self.chk[name] = c
            vrow.add_child(c)
        p.add_child(vrow)

        avrow = gui.Horiz(0.25 * em)
        self.btn["agent_view"] = gui.Button("Agent view")
        self.btn["agent_view"].toggleable = True
        self.btn["agent_view"].set_on_clicked(self._toggle_agent_view)
        self.cmb_sub = gui.Combobox()
        for s in ("exact", "locked"):
            self.cmb_sub.add_item(s)
        self.cmb_sub.set_on_selection_changed(lambda text, i: self._set_submode(text))
        self.cmb_variant = gui.Combobox()
        for v in ("clean", "marked"):
            self.cmb_variant.add_item(v)
        self.cmb_variant.set_on_selection_changed(lambda text, i: self._set_variant(text))
        self.chk_follow = gui.Checkbox("Follow latest")
        self.chk_follow.checked = True
        self.chk_follow.tooltip = FOLLOW_TIP
        self.chk_follow.set_on_checked(self._set_follow)
        for x in (self.btn["agent_view"], self.cmb_sub, self.cmb_variant, self.chk_follow):
            avrow.add_child(x)
        p.add_child(avrow)

        self.lbl_timeline_head = gui.Label("Timeline (one line per agent step; click for details)")
        p.add_child(self.lbl_timeline_head)
        self.lst_cards = gui.ListView()
        self.lst_cards.set_max_visible_items(9)
        self.lst_cards.set_on_selection_changed(self._on_card_selected)
        p.add_child(self.lst_cards)
        self.lbl_card = gui.Label("")
        p.add_child(self.lbl_card)
        trow = gui.Horiz(0.25 * em)
        self.thumb_row = trow
        self.thumbs = []
        for i in range(2):
            t = gui.ImageWidget()
            t.set_on_mouse(lambda ev, k=i: self._on_thumb_mouse(ev, k))
            self.thumbs.append(t)
            trow.add_child(t)
        p.add_child(trow)

        self.lbl_chat_head = gui.Label("Chat")
        p.add_child(self.lbl_chat_head)
        self.lst_chat = gui.ListView()
        self.lst_chat.set_max_visible_items(8)
        p.add_child(self.lst_chat)
        self.lbl_hint = gui.Label("Ctrl+click a point in the viewer to attach a hint; +/- change the point size")
        p.add_child(self.lbl_hint)
        mrow = gui.Horiz(0.25 * em)
        self.txt_msg = gui.TextEdit()
        self.txt_msg.placeholder_text = "task (before Run) or message to the agent; Enter sends"
        self.txt_msg.set_on_value_changed(lambda text: self._send())
        self.btn["send"] = gui.Button("Send")
        self.btn["send"].set_on_clicked(self._send)
        mrow.add_child(self.txt_msg)
        mrow.add_child(self.btn["send"])
        p.add_child(mrow)

        self.lbl_manual_head = gui.Label("Manual action (pch/1, {tool,args} or TOOL {ARGS})")
        p.add_child(self.lbl_manual_head)
        xrow = gui.Horiz(0.25 * em)
        self.manual_row = xrow
        self.txt_manual = gui.TextEdit()
        self.txt_manual.placeholder_text = 'view.preset {"preset":"top"}'
        self.btn["manual"] = gui.Button("Execute")
        self.btn["manual"].set_on_clicked(self._manual)
        xrow.add_child(self.txt_manual)
        xrow.add_child(self.btn["manual"])
        p.add_child(xrow)

        if self.replay is not None:
            self._init_playback()
        self.lbl_status = gui.Label("")
        p.add_child(self.lbl_status)

        w.set_on_layout(self._on_layout)
        w.set_on_tick_event(self._on_tick)
        w.set_on_close(self._on_close)

    # ------------------------------------------------------------------------------------------ helpers
    @property
    def model(self) -> Any:
        """The workspace model on screen (live controller's or the replay's)."""
        return self.replay.model if self.replay is not None else self.controller.model

    def state(self) -> Any:
        """The scene state shown in the viewer: the live engine's store, else the loaded scene."""
        if self.controller is not None and self.controller.engine is not None:
            return self.controller.engine.store.state
        return self.store.state if self.store is not None else None

    def _resolver(self) -> MembershipResolver | None:
        if self.replay is not None:
            return MembershipResolver.from_run_dir(self.replay.root, self.replay.events, self.mask3d_usage,
                                                   self.mask3d_masks)
        if self.controller is not None and self.controller.engine is not None:
            return MembershipResolver.from_engine(self.controller.engine)
        return None

    def _extent(self) -> tuple[float, np.ndarray]:
        """(diagonal in metres, centroid) of the active points, cached per scene revision (recomputing over
        ~400k points on every camera tick would stutter)."""
        st = self.state()
        if st is None:
            return 10.0, np.zeros(3)
        eng = self.controller.engine if self.controller is not None else None
        key = (id(eng if eng is not None else self.store), int(st.rev))
        if getattr(self, "_extent_cache", (None,))[0] != key:
            pts = np.asarray(st.xyz)[np.asarray(st.active, dtype=bool)]
            if len(pts):
                val = (ac.scene_diagonal(pts.min(axis=0), pts.max(axis=0)), pts.mean(axis=0))
            else:
                val = (10.0, np.zeros(3))
            self._extent_cache = (key, val)
        return self._extent_cache[1]

    def _scene_diag(self) -> float:
        return self._extent()[0]

    def _set_status(self, text: str) -> None:
        self.status = text
        self.lbl_status.text = ascii_text(text[:160])

    def _area(self) -> tuple[int, int, int, int]:
        r = self.window.content_rect
        pw = min(int(PANEL_EM * self.em), int(0.42 * r.width))
        return r.x, r.y, r.width - pw, r.height

    def human_camera(self) -> Any:
        """The human viewer camera as a contract ``Camera`` sized to the viewer's frame (for hints, trail picking
        and glyph sizing)."""
        f = self.widget3d.frame
        cam = self.widget3d.scene.camera
        c = self._extent()[1]
        dist = max(0.1, float(np.linalg.norm(c - np.asarray(cam.get_model_matrix())[:3, 3])))
        return camera_from_o3d(np.asarray(cam.get_model_matrix()), np.asarray(cam.get_projection_matrix()),
                               max(1, f.width), max(1, f.height), cam.get_near(), cam.get_far(), dist)

    # ------------------------------------------------------------------------------------------ layout / tick
    def _on_layout(self, ctx: Any) -> None:
        gui = self.gui
        r = self.window.content_rect
        ax, ay, aw, ah = self._area()
        self.panel.frame = gui.Rect(ax + aw, r.y, r.width - aw, r.height)
        chars = panel_chars(r.width - aw, self.em)
        if chars != self._line_chars:     # the panel width changed: re-cut the timeline lines
            self._line_chars = chars
            self._last["cards"] = None
            self._dirty = True
        full = gui.Rect(ax, ay, aw, ah)
        if self.av.on:
            # the agent view fills the same viewport as the 3D view (scale to fit, centred, grey margins)
            (lx, ly, lw, lh), margins = agent_view_layout((ax, ay, aw, ah), *self._agent_wh)
            box = gui.Rect(lx, ly, lw, lh)
            self.image.frame = box
            locked = self.av.submode == "locked"
            self.widget3d.frame = box if locked else full
            if locked:
                self.lock_sync.frame_set((lw, lh))
            for i, mw in enumerate(self.mattes):
                mw.visible = i < len(margins)
                if i < len(margins):
                    mw.frame = gui.Rect(*margins[i])
        else:
            self.widget3d.frame = full
            for mw in self.mattes:
                mw.visible = False
        em = self.em
        btext = self.banner.text if self.av.on else ""
        self.banner.visible = bool(btext)
        if btext:
            bw, bh = self._text_size(self.banner, btext.split("\n"), ctx)
            self.banner.frame = gui.Rect(ax + int(0.5 * em), ay + int(0.2 * em), min(aw - em, bw), bh)
        # the human-view colour legend: only when there is something to explain, never over the agent's image
        self.legend.visible = bool(self._legend_shown) and not self.av.on
        if self.legend.visible:
            lw, lh = self._text_size(self.legend, [t for t, _ in self._legend_shown], ctx, swatch=True)
            lw, lh = min(lw, aw - em), min(lh, ah - em)
            self.legend.frame = gui.Rect(ax + int(0.5 * em), ay + ah - lh - int(0.5 * em), lw, lh)

    def _text_size(self, widget: Any, lines: list[str], ctx: Any, swatch: bool = False) -> tuple[int, int]:
        """(width, height) pixels for an overlay holding ``lines``: Open3D's preferred size when a layout context
        is available, else an estimate from the em size (about 0.55 em per character, 1.35 em per line). The
        legend's height is always counted from its visible rows (a layout's preferred size may include the hidden
        ones)."""
        em = self.em
        est_w = int((0.55 * max((len(x) for x in lines), default=0) + (2.4 if swatch else 0.8)) * em)
        est_h = int((1.35 * max(1, len(lines)) + (0.6 if swatch else 0.2)) * em)
        if ctx is not None:
            try:
                sz = widget.calc_preferred_size(ctx, self.gui.Widget.Constraints())
                if sz.width > 0 and sz.height > 0:
                    return int(sz.width), (est_h if swatch else int(sz.height))
            except Exception:  # noqa: BLE001  (fall back to the estimate)
                pass
        return est_w, est_h

    def _set_legend(self, legend: list) -> None:
        """Fill the legend overlay rows (colour swatch + readable "obj:1 'board'") and hide unused rows."""
        rows = legend_rows(legend)
        self._legend_shown = rows
        for i, (row, sw, lab) in enumerate(self.legend_rows):
            if i < len(rows):
                text, rgb = rows[i]
                lab.text = ascii_text(text)
                row.visible = True
                sw.visible = rgb is not None
                if rgb is not None and self._legend_swatch[i] != rgb:
                    self._legend_swatch[i] = rgb
                    sw.update_image(self.o3d.geometry.Image(np.full((12, 12, 3), rgb, dtype=np.uint8)))
            else:
                lab.text = ""
                row.visible = False
        self.legend.visible = bool(rows) and not self.av.on
        self.window.set_needs_layout()

    def _mark_dirty(self) -> None:
        """Called (on the main thread) after model changes; the next tick refreshes the widgets once, so a burst
        of events costs one refresh."""
        self._dirty = True

    def _on_tick(self) -> bool:
        """Refresh after model changes, and keep the glyph's minimum on-screen size while the human camera moves.
        Returns True when a redraw is needed."""
        redraw = False
        if self._dirty:
            self._dirty = False
            self._refresh()
            redraw = True
        if self.lock_sync.tick(self.widget3d):  # re-apply the record's projection after a frame change
            self.window.post_redraw()
            redraw = True
        if self.av.on or not (self.flags.glyph or self.flags.trail):
            return redraw
        try:
            sig = np.round(np.asarray(self.widget3d.scene.camera.get_model_matrix()), 3).tobytes()
        except Exception:  # noqa: BLE001
            return redraw
        if sig != self._cam_sig:
            self._cam_sig = sig
            self._update_agent_layer(force=True)
            return True
        return redraw

    def _on_close(self) -> bool:
        self._closed = True
        if self.controller is not None:
            self.controller.close()
        return True

    # ------------------------------------------------------------------------------------------ glyph animation
    def _anim_timer(self) -> None:
        """Timer thread: ~40 times a second, post one animation tick to the main thread (never more
        than one pending, so a busy UI thread is never flooded and never blocked)."""
        while not self._closed:
            time.sleep(1.0 / ANIM_HZ)
            if not self._anim_pending:
                self._anim_pending = True
                try:
                    self.post(self._anim_tick)
                except Exception:  # noqa: BLE001  (window gone)
                    return

    def _sync_animator(self, t: float) -> None:
        """Feed the animator the model's agent camera poses: new poses are pushed (animated); a different model
        (new run, replay scrubbed backwards) resets it to rest at the model's last pose."""
        m = self.model
        poses = m.poses
        if m is not self._anim_model or len(poses) < self._anim_fed:
            self._anim_model = m
            self.animator.reset(poses, t)
            self._anim_fed = len(poses)
            return
        for p in poses[self._anim_fed:]:
            self.animator.push(p, t)  # a pose equal to the last one is ignored by the animator
        self._anim_fed = len(poses)

    def _anim_tick(self, t: float | None = None) -> bool:
        """Main thread: advance the glyph animation to time ``t`` (default: the clock) and redraw the glyph and
        frustum when the pose changed. Returns True when something was redrawn."""
        self._anim_pending = False
        t = self.clock() if t is None else float(t)
        self._sync_animator(t)
        smp = self.animator.sample(t)
        if smp.pose == self._anim_pose:
            return False
        self._anim_pose = smp.pose
        self._draw_glyph(smp.pose)
        self.window.post_redraw()
        return True

    def _draw_glyph(self, pose: dict[str, Any] | None) -> None:
        m = self.model
        for lab in self.glyph_labels:
            self.widget3d.remove_3d_label(lab)
        self.glyph_labels = []
        try:
            vc = self.human_camera()
        except Exception:  # noqa: BLE001
            vc = None
        labels = self.layer.update_glyph(self.widget3d.scene, camera=pose,
                                         label=f"agent {m.latest_render() or 'view'}", flags=self.flags,
                                         scene_diag=self._scene_diag(), view_cam=vc, hidden=self.av.on)
        for lab in labels:
            l3 = self.widget3d.add_3d_label(np.asarray(lab.pos, dtype=np.float32), ascii_text(lab.text))
            l3.color = self.gui.Color(*lab.rgb)
            self.glyph_labels.append(l3)

    # ------------------------------------------------------------------------------------------ keys
    def _on_key(self, ev: Any) -> Any:
        """``+`` / ``=`` / keypad ``+`` and ``-`` / keypad ``-``: the human view's point size."""
        gui = self.gui
        if ev.type == gui.KeyEvent.Type.DOWN and self.psize.handle_key(ev.key):
            set_point_size(self.widget3d.scene, self.psize.size)
            self._set_status(f"point size {self.psize.size:g} px (human view only; agent renders unchanged)")
            self.window.post_redraw()
            return gui.Widget.EventCallbackResult.CONSUMED
        return gui.Widget.EventCallbackResult.IGNORED

    # ------------------------------------------------------------------------------------------ refresh
    def _refresh(self) -> None:
        """Bring every widget in line with the model (main thread)."""
        m = self.model
        ctl = self.controller
        c = (controls_for(None, replay=True) if self.replay is not None else ctl.controls())
        title = f"{self.cfg.scene}  run {m.run_id or '(not started)'}"
        if ctl is not None and ctl.engine is not None:
            title += f"  [{ctl.mode}]"
        self.lbl_title.text = ascii_text(title)
        self._refresh_header()
        self.lbl_state.text = ascii_text(f"state {m.state.value}  scene_rev {m.scene_rev}  "
                                         f"{'MODEL THINKING...  ' if m.llm_in_flight else ''}{m.badges()}")
        self.lbl_budget.text = ascii_text(m.budget.text())
        for name in ("run", "step", "pause", "resume", "cancel", "approve", "deny", "send", "manual"):
            self.btn[name].enabled = bool(getattr(c, name))
        for x in (self.cmb_track, self.chk_edit, self.cmb_effort):
            x.enabled = bool(c.settings)
        self.btn["new"].enabled = ((self.replay is None or self._review) and ctl is not None and not ctl.busy
                                   and ctl.engine is not None)
        pa = m.pending_approval
        self.approval_box.visible = pa is not None
        if pa is not None:
            alines = m.approval_lines() if self.verbose else [plain_text(x) for x in m.approval_lines()]
            self.lbl_approval.text = "\n".join(x for line in alines for x in wrap(line, WRAP_N))
            self.lbl_approval_raw.text = ascii_text(pa.raw()[:1500])
        self.chk_ask.enabled = self.replay is None
        raw_lines = m.card_lines() if self.verbose else m.plain_card_lines()
        titles = [fit_line(t, self._line_chars) for t in raw_lines]  # full sentence in the card detail
        if titles != self._last["cards"]:
            self._last["cards"] = titles
            self.lst_cards.set_items(titles)
            self._sync_selection()  # follow latest: the newest card; else the pinned one
        chat = m.chat_lines(58) + ([f"-- {n}" for n in ctl.notices[-3:]] if ctl is not None else [])
        if chat != self._last["chat"]:
            self._last["chat"] = chat
            self.lst_chat.set_items([ascii_text(x) for x in chat])
        if ctl is not None and len(ctl.notices) != self._last.get("notices", 0):
            self._last["notices"] = len(ctl.notices)
            if ctl.notices:
                self._set_status(ctl.notices[-1])
        if m.scene_changes != self._last["scene"]:
            self._last["scene"] = m.scene_changes
            self._show_scene_cloud()
        if m.n_events != self._last["events"]:
            self._last["events"] = m.n_events
            self._update_agent_layer()
            self._anim_tick()
            if self.av.on:
                self._show_agent_view()
            self._show_card_detail()
        self._refresh_outcome()
        self._refresh_playback()
        self._apply_sections()
        self.window.set_needs_layout()
        self.window.post_redraw()

    # ------------------------------------------------------------------------------------------ header / outcome
    def _refresh_header(self) -> None:
        """The run header: the task question (large, always visible) and the task/scene/track/edit line."""
        m = self.model
        ctl = self.controller
        task = m.task_text or (ctl.cfg.task if ctl is not None else "") or ""
        question = m.question_text or (((self.replay.manifest.get("config") or {}).get("question") or None)
                                       if self.replay is not None else None)
        notes = []
        if self.scene_warning and self.replay is not None:
            notes.append(f"WARNING: {self.scene_warning}")
        if self.mask3d_note:          # visible in the plain view too (the status line is verbose only)
            notes.append(self.mask3d_note)
        # never cut: every option of a multiple-choice question stays visible (the panel scrolls)
        lines = header_lines(question, task, self.verbose, WRAP_BIG, notes)
        self.lbl_task.text = ascii_text("\n".join(lines))
        cfg = ctl.cfg if ctl is not None else self.cfg
        edit = m.edit if m.edit is not None else cfg.edit
        tid = self._task_id()
        bits = [f"task {tid}" if tid else "free task", f"scene {m.scene_id or cfg.scene}",
                f"track {m.track or cfg.track}", f"edits {'on' if edit else 'off'}"]
        self.lbl_taskinfo.text = ascii_text(" | ".join(bits))

    def _family(self) -> str | None:
        cfg = self.controller.cfg if self.controller is not None else self.cfg
        tid = cfg.task_id
        if tid is None and self.replay is not None:
            tid = (self.replay.manifest.get("config") or {}).get("task_id")
        return family_of(tid)

    def _refresh_outcome(self) -> None:
        """When the run ends: the banner, the answer in large text, details, the red grounding overlay with boxes
        and the END marker; the GT verdict when ground truth is shown."""
        m = self.model
        ov = build_outcome(m, self._family())
        self.outcome_box.visible = ov is not None
        key = (id(m), m.n_events) if ov is not None else None
        if ov is None:
            if self._outcome_for is not None:
                self._outcome_for = None
                self._clear_overlay("ground")
            return
        self.lbl_banner.text = ascii_text(ov.banner)
        self.lbl_banner.text_color = self.gui.Color(*ov.banner_rgb)
        headline = ov.headline if self.verbose else plain_text(ov.headline)
        self.lbl_headline.text = ascii_text("\n".join(wrap(headline, WRAP_BIG)[:6]))
        self.lbl_outcome.text = ascii_text(
            "\n".join(x for line in [ov.detail] + ov.lines() for x in wrap(line, WRAP_N)))
        if self.chk_gt.checked and self.verdict is not None:
            from pcharness.gui.truth import verdict_text

            self.lbl_verdict.text = ascii_text("\n".join(wrap(verdict_text(self.verdict), WRAP_N)))
            self.lbl_verdict.visible = True
        elif self._sample_verdict() is not None:  # a replayed sample's expected.json (display only)
            self.lbl_verdict.text = ascii_text("\n".join(wrap(self._sample_verdict(), WRAP_N)))
            self.lbl_verdict.visible = True
        else:
            self.lbl_verdict.visible = False
        if key == self._outcome_for:
            return
        self._outcome_for = key
        st = self.state()
        ids = []
        if m.run_root is not None:
            for g in ov.grounding:
                if g.point_ids:
                    try:
                        ids.append(np.load(m.run_root / g.point_ids, allow_pickle=False).astype(np.int64))
                    except (OSError, ValueError):
                        pass
        boxes = [(f"{g.role} {g.hypothesis}", g.box) for g in ov.grounding if g.box]
        if st is not None:
            self._show_overlay("ground", np.asarray(st.xyz), ids, GROUND_RGB, boxes)
        self._update_agent_layer(force=True)
        if self.chk_gt.checked:
            self._request_verdict()

    def _sample_verdict(self) -> str | None:
        """``Reference: ...`` from the replayed sample's ``expected.json`` (display only), or None."""
        from pcharness.cli.samples import expected_verdict

        v = expected_verdict(self.replay.root if self.replay is not None else None)
        return f"Reference: {v[0]}" if v else None

    def _clear_overlay(self, group: str) -> None:
        self.overlays.clear(self.widget3d.scene, group)
        for lab in self.overlay_labels.pop(group, []):
            self.widget3d.remove_3d_label(lab)

    def _show_overlay(self, group: str, xyz: np.ndarray, ids: list, rgb: Any, boxes: list) -> None:
        self._clear_overlay(group)
        labels = self.overlays.show(self.widget3d.scene, group, xyz, ids, rgb, boxes,
                                    point_size=self.psize.size + 2.0)
        out = []
        for lab in labels:
            l3 = self.widget3d.add_3d_label(np.asarray(lab.pos, dtype=np.float32), ascii_text(lab.text))
            l3.color = self.gui.Color(*lab.rgb)
            out.append(l3)
        self.overlay_labels[group] = out

    # ------------------------------------------------------------------------------------------ ground truth
    def _toggle_gt(self, on: bool) -> None:
        """"Show ground truth" (default off): loads the task's GT through the evaluator process on a helper thread
        (display only), shows it in words and as a green overlay with boxes, and the verdict once the run ends."""
        if not on:
            self._clear_overlay("gt")
            self.lbl_gt.visible = False
            self.lbl_verdict.visible = False
            self.window.set_needs_layout()
            return
        if self.truth is None:
            self._load_truth()
        else:
            self._show_truth()
        if self.model.finished:
            self._request_verdict()

    def _load_truth(self, wait: bool = False) -> None:
        if self._truth_loading or not self._gt_available():
            return
        self._truth_loading = True
        self.lbl_gt.text = "loading ground truth..."
        self.lbl_gt.visible = True
        task_file, task_id, private = self.task_file, self._task_id(), self.private_dir
        run = self.replay.root if self.replay is not None else None

        def work() -> None:
            from pcharness.gui.truth import load_truth

            try:
                tv = load_truth(task_file, task_id, private, run_dir=run)
                self.post(lambda: self._set_truth(tv, None))
            except Exception as e:  # noqa: BLE001
                self.post(lambda: self._set_truth(None, f"ground truth unavailable: {e}"))
        if wait:
            work()
        else:
            threading.Thread(target=work, name="pch-gui-truth", daemon=True).start()

    def _set_truth(self, tv: Any, err: str | None) -> None:
        self._truth_loading = False
        self.truth = tv
        if err:
            self.lbl_gt.text = ascii_text(err[:200])
            return
        if self.chk_gt.checked:
            self._show_truth()

    def _show_truth(self) -> None:
        tv = self.truth
        st = self.state()
        self.lbl_gt.text = ascii_text("\n".join(x for line in tv.lines() for x in wrap(line, WRAP_N)))
        self.lbl_gt.visible = True
        xyz = np.asarray(st.xyz) if st is not None else None
        if xyz is not None:
            ids = [a for v in tv.roles.values() for a in v]
            self._show_overlay("gt", xyz, ids, GT_RGB, [(f"GT {r}", b) for r, b in tv.boxes(xyz)])
        self.window.set_needs_layout()
        self.window.post_redraw()

    def _request_verdict(self, wait: bool = False) -> None:
        m = self.model
        if not self._gt_available() or m.run_root is None or not m.finished:
            return
        key = (str(m.run_root), m.n_events)
        if self._verdict_for == key:
            return
        self._verdict_for = key
        task_file, task_id, private, run = self.task_file, self._task_id(), self.private_dir, m.run_root

        def work() -> None:
            from pcharness.gui.truth import load_verdict

            try:
                v = load_verdict(task_file, task_id, private, run)
            except Exception as e:  # noqa: BLE001
                v = {"infra_failed": True, "outcome": f"not scored ({e})"}
            self.post(lambda: self._set_verdict(v))
        if wait:
            work()
        else:
            threading.Thread(target=work, name="pch-gui-verdict", daemon=True).start()

    def _set_verdict(self, v: dict[str, Any]) -> None:
        self.verdict = v
        self._mark_dirty()

    def _show_scene_cloud(self) -> None:
        st = self.state()
        sc = self.widget3d.scene
        if st is None:
            return
        members = replay_selections(self.replay.events[:self.replay.position]) if self.replay is not None else None
        given = (self.model.given or {}).get("handle") or self._recorded_given()
        legend = show_scene(sc, st, self.flags.highlight, point_size=self.psize.size, members=members, given=given)
        sc.show_geometry(SCENE_GEOMETRY, not (self.av.on and self.av.submode == "locked"))
        self._legend_base = legend
        self._set_legend(legend + self._observer_legend())
        if self._cam_sig is None:
            pts = np.asarray(st.xyz)[np.asarray(st.active, dtype=bool)]
            bbox = self.o3d.geometry.AxisAlignedBoundingBox(pts.min(axis=0), pts.max(axis=0))
            self.widget3d.setup_camera(60.0, bbox, bbox.get_center())
            self._cam_sig = b"init"

    def _recorded_given(self) -> str | None:
        """The given object's handle recorded in ``run.json`` (replay before ``o:0`` was reached), else None."""
        if self.replay is None:
            return None
        g = (self.replay.manifest.get("config") or {}).get("given") or {}
        return g.get("handle") if isinstance(g, dict) else None

    def _ego(self) -> dict[str, Any] | None:
        """The run's observer pose: the model's (``run.json`` / ``view.ego`` results), else the
        live engine's ``ego_pose``."""
        ego = self.model.ego
        eng = self.controller.engine if self.controller is not None else None
        pose = getattr(eng, "ego_pose", None) if eng is not None else None
        if ego is None and pose is not None:
            ego = {"position": list(pose.position), "yaw_deg": float(pose.yaw_deg)}
        return ego

    def _observer_legend(self) -> list[tuple[str, str, tuple[int, int, int]]]:
        return ([(OBSERVER_LEGEND, "", OBSERVER_RGB8)]
                if self.flags.observer and self._ego() is not None and not self.av.on else [])

    def _update_observer(self) -> None:
        """Draw (or remove) the observer of a situated run: a cone at the eye, pointing along the pose's yaw.
        The eye is the run's own ``view.ego`` eye when it called that tool, else 1.6 m above the floor estimate
        ``view.ego`` uses, computed on a helper thread (plane proposals)."""
        sc = self.widget3d.scene
        ego = self._ego()
        show = bool(ego is not None and self.flags.observer and not self.av.on)
        if not show:
            if sc.has_geometry(OBSERVER_GEOMETRY):
                sc.remove_geometry(OBSERVER_GEOMETRY)
            self._observer_key = None
            return
        key = (tuple(ego.get("position") or ()), ego.get("yaw_deg"), tuple(ego.get("eye") or ()))
        if key == getattr(self, "_observer_key", None) and sc.has_geometry(OBSERVER_GEOMETRY):
            return
        self._observer_key = key
        if ego.get("eye"):
            eye = ego["eye"]
            self._draw_observer(observer_marker(ego["position"], ego["yaw_deg"], eye[2], exact=True), key)
            return
        st = self.state()
        if st is None:
            return

        def work() -> None:
            try:
                eye_z, floor_z = ego_eye_z(st, ego["position"][0], ego["position"][1])
            except Exception as e:  # noqa: BLE001  (display only)
                self.post(lambda: self._set_status(f"observer: no floor estimate ({e})"))
                return
            mk = observer_marker(ego["position"], ego["yaw_deg"], eye_z, floor_z=floor_z)
            self.post(lambda: self._draw_observer(mk, key))
        if getattr(self, "_observer_sync", False):
            work()
        else:
            threading.Thread(target=work, name="pch-gui-observer", daemon=True).start()

    def _draw_observer(self, marker: Any, key: Any) -> None:
        if key != getattr(self, "_observer_key", None) or not self.flags.observer or self.av.on:
            return
        sc = self.widget3d.scene
        if sc.has_geometry(OBSERVER_GEOMETRY):
            sc.remove_geometry(OBSERVER_GEOMETRY)
        sc.add_geometry(OBSERVER_GEOMETRY, observer_mesh(marker), unlit_material())
        self.observer = marker
        self.window.post_redraw()

    def _clear_labels(self) -> None:
        for lab in self.labels:
            self.widget3d.remove_3d_label(lab)
        self.labels = []

    def _update_agent_layer(self, force: bool = False) -> None:
        m = self.model
        key = (m.n_events, self.flags, self.av.on, self._cam_sig if force else None)
        if key == self._last["viz"] and not force:
            return
        self._last["viz"] = key
        view = m.agent_view or {}
        try:
            vc = self.human_camera()
        except Exception:  # noqa: BLE001  (no camera yet)
            vc = None
        # the glyph and frustum follow the animator; the rest is drawn here
        labels = self.layer.update(self.widget3d.scene, camera=None, crop=view.get("crop"),
                                   label=f"agent {m.latest_render() or 'view'}", trail=trail_pairs(m),
                                   flags=self.flags, scene_diag=self._scene_diag(), view_cam=vc, hidden=self.av.on,
                                   path=m.poses, finish=m.poses[-1] if (m.finished and m.poses) else None,
                                   background=HUMAN_BG[:3])
        self._show_picks(m.picks)
        self._update_observer()
        if not (self.av.on and self.av.submode == "locked"):
            self._clear_labels()
            for lab in labels:
                l3 = self.widget3d.add_3d_label(np.asarray(lab.pos, dtype=np.float32), ascii_text(lab.text))
                l3.color = self.gui.Color(*lab.rgb)
                self.labels.append(l3)
            for key, xyz in m.picks:
                l3 = self.widget3d.add_3d_label(np.asarray(xyz, dtype=np.float32), ascii_text(f"pick {key}"))
                l3.color = self.gui.Color(*PICK_RGB)
                self.labels.append(l3)
        self._anim_pose = None  # the full update removed the glyph: the next tick redraws it
        if self._anim_model is not None:
            self._anim_tick()

    def _show_picks(self, picks: list[tuple[str, list[float]]]) -> None:
        """Red spheres at the points the agent picked (``select.pick``) up to the step shown; the latest is larger."""
        sc = self.widget3d.scene
        for i in range(self._n_pick_geoms):
            if sc.has_geometry(f"{PICK_GEOMETRY}{i}"):
                sc.remove_geometry(f"{PICK_GEOMETRY}{i}")
        self._n_pick_geoms = len(picks)
        r = max(0.01, 0.008 * self._scene_diag())
        for i, (_, xyz) in enumerate(picks):
            mesh = self.o3d.geometry.TriangleMesh.create_sphere(radius=r * (1.6 if i == len(picks) - 1 else 1.0))
            mesh.translate(np.asarray(xyz, dtype=np.float64))
            mesh.paint_uniform_color(list(PICK_RGB))
            sc.add_geometry(f"{PICK_GEOMETRY}{i}", mesh, unlit_material())

    def _show_card_detail(self) -> None:
        m = self.model
        key = self.av.shown_card(m)
        card = m.cards.get(key) if key else None
        if card is None:
            self.lbl_card.text = ""
            return
        run_over = m.finished and m.is_last_card(card.key)
        if not self.verbose:  # plain mode: the full plain sentence only, no structured data
            self.lbl_card.text = "\n".join(wrap(plain_card(card, m.handle_info, run_over), self._line_chars))
            for i in range(2):
                self.thumbs[i].visible = False
                self._thumb_paths[i] = None
            return
        lines = [card.sentence(m.handle_info, run_over), "",
                 f"{card.key}  {card.tool}  [{card.status}]  actor {card.actor}"]
        if card.memo:
            lines.append(f"memo (the agent's note): {card.memo}")
        if card.args is not None:
            lines.append(f"args: {json.dumps(card.args, separators=(',', ':'))[:300]}")
        if card.result:
            lines.append(f"result: {json.dumps(card.result, separators=(',', ':'))[:400]}")
        if card.error_code:
            lines.append(f"error {card.error_code}: {(card.error_message or '')[:160]}")
        if card.created:
            lines.append(f"created: {', '.join(card.created)}")
        if card.warnings:
            lines.append(f"warnings: {', '.join(card.warnings)}")
        if card.approval:
            lines.append(f"approval: {card.approval.get('summary') or ''} -> {card.approval.get('resolved')}")
        self.lbl_card.text = ascii_text("\n".join(x for line in lines for x in wrap(line, self._line_chars)))
        for i in range(2):
            im = card.images[i] if i < len(card.images) else None
            path = m.image_path(im.render_id, im.variant) if im is not None else None
            if path is not None and path.exists():
                self.thumbs[i].update_image(self.o3d.geometry.Image(thumbnail(path)))
                self.thumbs[i].visible = True
                self._thumb_paths[i] = (im.render_id, im.variant)
            else:
                self.thumbs[i].visible = False
                self._thumb_paths[i] = None

    # ------------------------------------------------------------------------------------------ agent view
    def _toggle_agent_view(self) -> None:
        if self.av.on:
            self._leave_agent_view()
        else:
            self._enter_agent_view(self.av.submode)

    def _enter_agent_view(self, submode: str) -> None:
        if self.av.target(self.model) is None:
            self._set_status("agent view: no agent render yet")
            self.btn["agent_view"].is_on = False
            return
        cam = self.widget3d.scene.camera
        saved = (np.asarray(cam.get_model_matrix()).copy(), np.asarray(cam.get_projection_matrix()).copy(),
                 cam.get_near(), cam.get_far(), self.widget3d.frame.width, self.widget3d.frame.height)
        if not self.av.on:
            cor = self.widget3d.center_of_rotation
            self._saved_cor = None if cor is None else np.asarray(cor, dtype=np.float32).copy()
        self.av.enter(saved, submode)
        self.btn["agent_view"].is_on = True
        self._update_agent_layer(force=True)
        self._show_agent_view()

    def _leave_agent_view(self) -> None:
        saved = self.av.leave()
        self.btn["agent_view"].is_on = False
        self._unlock()
        self.image.visible = False
        self.widget3d.visible = True
        self.banner.visible = False
        self.banner.text = ""
        if saved is not None:
            restore_camera(self.widget3d.scene.camera, saved)
        if self._saved_cor is not None:  # the human orbit centre too (locked mode moved it to the agent target)
            self.widget3d.center_of_rotation = self._saved_cor
            self._saved_cor = None
        self._locked_for = None
        self._update_agent_layer(force=True)
        self.window.set_needs_layout()

    def _unlock(self) -> None:
        sc = self.widget3d.scene
        if sc.has_geometry(LOCKED_GEOMETRY):
            sc.remove_geometry(LOCKED_GEOMETRY)
        sc.show_geometry(SCENE_GEOMETRY, True)
        sc.set_background(list(HUMAN_BG))
        sc.view.set_post_processing(True)
        self.lock_sync.release()
        self._clear_labels()

    def _show_agent_view(self) -> None:
        t = self.av.target(self.model)
        if t is None:
            return
        self.banner.text = ascii_text(t["banner"].replace("  -- ", "\n"))  # the stale-scene note on line 2
        self.banner.visible = True
        cam = (t["record"] or {}).get("camera") or {}
        self._agent_wh = (int(cam.get("width") or 640), int(cam.get("height") or 478))
        if self.av.submode == "exact":
            self._unlock()
            self._locked_for = None
            self.widget3d.visible = False
            self.image.visible = True
            if t["image_path"] is not None and Path(t["image_path"]).exists():
                self.image.update_image(self.o3d.io.read_image(str(t["image_path"])))
        else:
            self.image.visible = False
            self.widget3d.visible = True
            key = (t["render_id"], self.model.scene_changes)
            if key != self._locked_for:
                self._locked_for = key
                self._lock(t["record"])
        self.window.set_needs_layout()

    def _lock(self, record: dict[str, Any]) -> None:
        st = self.state()
        if st is None:
            self._set_status("locked 3D needs the scene geometry (not loaded)")
            return
        params = locked3d_params(record)
        resolve = self._resolver()

        hidden = stored_cutaway_hidden(self.model.run_root, record)  # None for old runs

        def compute() -> None:
            try:
                keep = cutaway_keep(st, params, hidden=hidden)
            except Exception as e:  # noqa: BLE001
                keep = None
                self.post(lambda: self._set_status(f"cutaway recompute failed: {e!r}"))
            self.post(lambda: self._apply_lock(st, params, resolve, keep))
        threading.Thread(target=compute, name="pch-gui-cutaway", daemon=True).start()

    def _apply_lock(self, st: Any, params: Any, resolve: Any, keep: Any) -> None:
        if not (self.av.on and self.av.submode == "locked"):
            return
        sc = self.widget3d.scene
        sc.show_geometry(SCENE_GEOMETRY, False)
        # splat size from the fitted rectangle the layout gives the widget (its frame may not be laid out yet)
        _, _, _, lh = letterbox(self._area(), params.width, params.height)
        show_locked3d(sc, st, params, resolve, keep, point_scale=max(1e-3, lh / params.height))
        self.lock_sync.lock(self.widget3d, params)  # exact record camera + orbit about its target
        self._clear_labels()
        if resolve is not None:
            for alias, xyz in mark_anchors(st, params, resolve).items():
                lab = self.widget3d.add_3d_label(np.asarray(xyz, dtype=np.float32), str(alias))
                lab.color = self.gui.Color(1.0, 1.0, 1.0)
                self.labels.append(lab)
        self.window.post_redraw()

    def _set_submode(self, text: str) -> None:
        self.av.submode = text
        if self.av.on:
            self._show_agent_view()

    def _set_variant(self, text: str) -> None:
        self.av.variant = text
        if self.av.on:
            self._show_agent_view()

    def _set_follow(self, on: bool) -> None:
        """The "Follow latest" checkbox: ON jumps to the newest step and keeps following; OFF pins the step shown."""
        if on:
            self.av.set_follow(True)
            self._set_status("following the latest step")
        else:
            self.av.pin_current(self.model)
            self._set_status("follow latest off: the selected step stays on screen")
        self._sync_selection()
        self._show_card_detail()
        if self.av.on:
            self._show_agent_view()

    def _sync_selection(self) -> None:
        """Timeline highlight and the follow checkbox from the view-model."""
        self.chk_follow.checked = self.av.follow
        key = self.av.shown_card(self.model)
        keys = list(self.model.cards)
        if key in keys and self.lst_cards.selected_index != keys.index(key):
            self._syncing = True   # a programmatic selection is not a user pick (should Open3D ever call back)
            try:
                self.lst_cards.selected_index = keys.index(key)
            finally:
                self._syncing = False

    def select_render(self, render_id: str) -> None:
        """Select the step that produced ``render_id`` (timeline + agent view; turns follow off unless it is the
        newest step)."""
        card = self.model.card_for_render(render_id)
        if card is not None:
            self.av.select_step(self.model, card.key, render_id)
        else:
            self.av.set_follow(False)
            self.av.selected = render_id
        self._sync_selection()
        self._show_card_detail()
        if self.av.on:
            self._show_agent_view()

    # ------------------------------------------------------------------------------------------ events
    def _on_card_selected(self, value: str, double: bool) -> None:
        if self._syncing:
            return
        keys = list(self.model.cards)
        i = self.lst_cards.selected_index
        if 0 <= i < len(keys):
            self.av.select_step(self.model, keys[i])
            self.chk_follow.checked = self.av.follow
            card = self.model.cards[keys[i]]
            if card.renders:
                if self.av.on or double:
                    if not self.av.on:
                        self._enter_agent_view("exact")
                    else:
                        self._locked_for = None  # clicking a card always snaps locked 3D back to its exact camera
                        self._show_agent_view()
            self._show_card_detail()

    def _on_thumb_mouse(self, ev: Any, k: int) -> Any:
        if ev.type == self.gui.MouseEvent.Type.BUTTON_DOWN and self._thumb_paths[k] is not None:
            rid, variant = self._thumb_paths[k]
            card = self.model.card_for_render(rid)
            if card is not None:
                self.av.select_step(self.model, card.key, rid)
            else:
                self.av.set_follow(False)
                self.av.selected = rid
            if variant != "composite":  # the composite thumbnail shows View 1's render in the agent view
                self.av.variant = variant
            self._sync_selection()
            self.av.submode = "exact"
            if self.av.on:
                self._show_agent_view()
            else:
                self._enter_agent_view("exact")
            return self.gui.Widget.EventCallbackResult.CONSUMED
        return self.gui.Widget.EventCallbackResult.IGNORED

    def _on_image_mouse(self, ev: Any) -> Any:
        return self.gui.Widget.EventCallbackResult.IGNORED

    def _on_mouse(self, ev: Any) -> Any:
        gui = self.gui
        T = gui.MouseEvent.Type
        f = self.widget3d.frame
        x, y = ev.x - f.x, ev.y - f.y
        if ev.type == T.BUTTON_DOWN and ev.is_modifier_down(gui.KeyModifier.CTRL):
            if not self.av.on:
                self.request_hint((x, y))
            return gui.Widget.EventCallbackResult.CONSUMED
        if ev.type == T.BUTTON_DOWN:
            self._press = (x, y)
        elif ev.type == T.BUTTON_UP and self._press is not None:
            moved = abs(x - self._press[0]) + abs(y - self._press[1])
            self._press = None
            if moved < 4 and self.flags.trail and not self.av.on:
                self.click_trail((x, y))
        return gui.Widget.EventCallbackResult.IGNORED

    def click_trail(self, xy: tuple[float, float]) -> str | None:
        """Select the step of the trail glyph under a click (viewer-local pixels); returns its render ID."""
        pairs = trail_pairs(self.model)
        if not pairs:
            return None
        from pcharness.contracts import Camera

        eyes = [Camera.from_dict(c).eye for _, c in pairs]
        i = ac.pick_trail(self.human_camera(), xy, eyes)
        if i is None:
            return None
        rid = pairs[i][0]
        self.select_render(rid)
        self._set_status(f"trail: selected {rid}")
        return rid

    def request_hint(self, xy: tuple[float, float], wait: bool = False) -> None:
        """Ctrl+click: snapshot the human view, pick exactly, show the point and hold the hint for the next
        message. The snapshot render runs on a helper thread (GUI-owned CPU renderer)."""
        st = self.state()
        if st is None:
            self._set_status("hint: no scene geometry loaded")
            return
        cam = self.human_camera()
        px = (int(np.floor(xy[0])), int(np.floor(xy[1])))

        def work() -> None:
            try:
                snap = snapshot_human_view(st, cam)
                cur = self.state()
                hint = pick_hint(snap, px, cur)
                self.post(lambda: self._set_hint(hint))
            except StaleHintError as e:
                self.post(lambda: self._set_status(str(e)))
            except Exception as e:  # noqa: BLE001
                self.post(lambda: self._set_status(f"hint failed: {e!r}"))
        if wait:
            work()
        else:
            threading.Thread(target=work, name="pch-gui-hint", daemon=True).start()

    def _set_hint(self, hint: PendingHint | None) -> None:
        sc = self.widget3d.scene
        if sc.has_geometry(HINT_GEOMETRY):
            sc.remove_geometry(HINT_GEOMETRY)
        self.pending_hint = hint
        if hint is None:
            self.lbl_hint.text = "hint: no point under the cursor (Ctrl+click on a point)"
            return
        mesh = self.o3d.geometry.TriangleMesh.create_sphere(radius=max(0.01, 0.006 * self._scene_diag()))
        mesh.translate(np.asarray(hint.xyz, dtype=np.float64))
        mesh.paint_uniform_color([0.0, 1.0, 1.0])
        sc.add_geometry(HINT_GEOMETRY, mesh, unlit_material())
        self.lbl_hint.text = ascii_text(hint.describe() + "  (attached to your next message)")

    def _send(self) -> None:
        text = self.txt_msg.text_value
        ctl = self.controller
        if ctl is None:
            return
        if ctl.engine is None and not ctl.cfg.task and text.strip() and self.pending_hint is None:
            ctl.configure(task=text.strip())  # before the first run: the first message is the task
            self.txt_msg.text_value = ""
            self._set_status(f"task set: {text.strip()[:80]}")
            return
        err = ctl.send(text, self.pending_hint, state=self.state())
        if err is None:
            self.txt_msg.text_value = ""
            self._set_hint_cleared()
        else:
            self._set_status(err)
            if self.pending_hint is not None and "scene_rev" in err:
                self._set_hint_cleared()
        self._refresh()

    def _set_hint_cleared(self) -> None:
        sc = self.widget3d.scene
        if sc.has_geometry(HINT_GEOMETRY):
            sc.remove_geometry(HINT_GEOMETRY)
        self.pending_hint = None
        self.lbl_hint.text = "Ctrl+click a point in the viewer to attach a hint"

    def _manual(self) -> None:
        line = self.txt_manual.text_value.strip()
        if line and self.controller is not None:
            self.controller.manual(line)

    def _run(self) -> None:
        self._take_task()
        self.controller.run()

    def _step(self) -> None:
        self._take_task()
        self.controller.step()

    def _take_task(self) -> None:
        ctl = self.controller
        if ctl.engine is None and not ctl.cfg.task and self.txt_msg.text_value.strip():
            ctl.configure(task=self.txt_msg.text_value.strip())
            self.txt_msg.text_value = ""

    def _pause(self) -> None:
        self.controller.pause()

    def _resume(self) -> None:
        self.controller.resume()

    def _cancel(self) -> None:
        self.controller.cancel()

    def _decide(self, approve: bool) -> None:
        ok = self.controller.decide(approve)
        if not ok:
            self._set_status("decision refused (token voided by a commit, or nothing pending)")

    def _configure(self, **kw: Any) -> None:
        try:
            self.controller.configure(**kw)
        except (ValueError, AttributeError) as e:
            self._set_status(str(e))

    def _toggle_ask(self, on: bool) -> None:
        """"Ask me before edits": off = edits are approved automatically (the card says auto-approved)."""
        if self.controller is not None:
            self.controller.set_ask_before_edits(bool(on))
            self._set_status("edits need your approval" if on else
                             "edits are auto-approved (working copy only; Undo can revert)")

    def _new_run(self) -> None:
        if self._review:  # leave the playback of the finished run first
            self.replay, self._review, self._sel_key = None, False, None
            self._anim_model = None
        if self.controller is not None and self.controller.new_run():
            if self.av.on:
                self._leave_agent_view()
            self._last = {"events": -1, "scene": -1, "cards": None, "chat": None, "viz": None}
            self.av.set_follow(True)
            self.verdict = None
            self._verdict_for = None
            self._outcome_for = None
            self._clear_overlay("ground")
            self._refresh()

    def _toggle_flag(self, name: str, on: bool) -> None:
        self.flags = VizFlags(**{**self.flags.__dict__, name: bool(on)})
        if name == "highlight":
            self._show_scene_cloud()
        elif name == "observer":
            self._set_legend(self._legend_base + self._observer_legend())
        self._update_agent_layer(force=True)
        self.window.post_redraw()

    # ------------------------------------------------------------------------------------------ playback
    def _init_playback(self) -> None:
        """Slider over the steps of :attr:`replay` (at its current step)."""
        n = len(self.replay.steps()) - 1
        self.sld.set_limits(0, max(1, n))
        self.sld.int_value = self.replay.step_index
        self._refresh_playback()

    def _playback_available(self) -> bool:
        return self.replay is not None or (self.controller is not None and self.controller.model.finished
                                           and self.controller.model.run_root is not None
                                           and not self.controller.busy)

    def _ensure_review(self) -> bool:
        """A finished live run: switch to playing back its run directory (display only; New run leaves it)."""
        if self.replay is not None:
            return True
        if not self._playback_available():
            return False
        self.replay = ReplayModel(self.controller.model.run_root)
        self._review = True
        self._last = {"events": -1, "scene": -1, "cards": None, "chat": None, "viz": None}
        self._init_playback()
        return True

    def _refresh_playback(self) -> None:
        self.play_box.visible = self._playback_available()
        if self.replay is None:
            self.lbl_step.text = ""
            self.btn["step_back"].enabled = self.play_box.visible   # a finished live run: already at its last step
            self.btn["step_fwd"].enabled = False
            return
        i, n = self.replay.step_index, len(self.replay.steps()) - 1
        self.lbl_step.text = f"step {i} of {n}"
        self.btn["step_back"].enabled = i > 0
        self.btn["step_fwd"].enabled = i < n

    def _goto_step(self, k: int) -> None:
        """Show playback step ``k``: timeline, agent view and glyph, trail, highlights and outcome as at that step
        (the glyph jumps backward and animates forward, by the animator's own rules)."""
        self.replay.goto_step(k)
        self.sld.int_value = self.replay.step_index
        self.av.set_follow(True)  # the step's own card and image
        sel = tuple((h, n, len(i)) for h, n, i in replay_selections(self.replay.events[:self.replay.position]))
        if sel != self._sel_key:
            self._sel_key = sel
            self._last["scene"] = -1  # redraw the highlights of this step
        self._refresh()

    def _on_scrub(self, value: float) -> None:
        if self._ensure_review():
            self._goto_step(int(value))

    def _scrub_card(self, d: int) -> None:
        """Step back (``d < 0``) or forward (``d > 0``) by one step."""
        if self._ensure_review():
            self._goto_step(self.replay.step_index + int(d))

    # ------------------------------------------------------------------------------------------ verbose
    def _set_verbose(self, on: bool) -> None:
        """The "Verbose" toggle: ON = the full panel; OFF = only the plain sections (viewmodel.PLAIN_SECTIONS)."""
        self.verbose = bool(on)
        self.chk_verbose.checked = self.verbose
        self._last["cards"] = None
        self._outcome_for = None
        self._refresh()
        self._show_card_detail()

    def section_widgets(self) -> dict[str, list[Any]]:
        """Widgets of each panel section that the Verbose toggle hides (sections kept in plain mode keep their own
        visibility logic: outcome when finished, approval when pending, ground truth when available, playback)."""
        return {"task_info": [self.lbl_taskinfo], "outcome_details": [self.lbl_outcome],
                "run_info": [self.lbl_title, self.lbl_state], "budget": [self.lbl_budget],
                "approval_raw": [self.approval_details],
                "settings": [self.lbl_track, self.cmb_track, self.chk_edit, self.lbl_effort, self.cmb_effort],
                "ask_edits": [self.chk_ask], "viz_flags": [self.viz_row],
                "agent_view_options": [self.cmb_sub, self.cmb_variant], "thumbnails": [self.thumb_row],
                "chat": [self.lbl_chat_head, self.lst_chat], "hint": [self.lbl_hint],
                "manual": [self.lbl_manual_head, self.manual_row], "status": [self.lbl_status]}

    def _apply_sections(self) -> None:
        shown = panel_sections(self.verbose)
        for name, widgets in self.section_widgets().items():
            for wd in widgets:
                wd.visible = shown[name]


def restore_camera(o3d_camera: Any, saved: tuple) -> None:
    """Restore an Open3D camera from ``(model, projection, near, far, width, height)`` as saved on entering the
    agent view (exactly: same projection matrix entries and pose)."""
    import open3d.visualization.rendering as R

    M, P, near, far, w, h = saved
    M = np.asarray(M, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    if abs(P[3, 3]) < 1e-9:
        fov = float(np.degrees(2.0 * np.arctan(1.0 / P[1, 1])))
        o3d_camera.set_projection(fov, float(P[1, 1] / P[0, 0]), float(near), float(far), R.Camera.FovType.Vertical)
    else:
        hw, hh = 1.0 / P[0, 0], 1.0 / P[1, 1]
        cx, cy = -P[0, 3] * hw, -P[1, 3] * hh
        o3d_camera.set_projection(R.Camera.Projection.Ortho, cx - hw, cx + hw, cy - hh, cy + hh, float(near),
                                  float(far))
    eye = M[:3, 3]
    o3d_camera.look_at(list(eye - M[:3, 2]), list(eye), list(M[:3, 1]))


def run_app(cfg: GuiConfig, replay: str | None = None, task_file: str | None = None,
            private_dir: str | None = None) -> int:
    """Open the window and run the GUI event loop on the main thread. Returns an exit code."""
    problem = display_problem()
    if problem:
        print(f"pch gui: {problem}", file=sys.stderr)
        return 1
    import open3d.visualization.gui as gui

    def stage(msg: str) -> None:
        print(f"pch gui: {msg}", file=sys.stderr, flush=True)

    app = gui.Application.instance
    stage("initializing Open3D")
    app.initialize()
    stage("building the window and loading the scene")
    GuiApp(cfg, replay, task_file=task_file, private_dir=private_dir)
    stage("window open (close it to exit)")
    app.run()
    stage("window closed")
    return 0


__all__ = ["GuiApp", "agent_view_layout", "display_problem", "letterbox", "panel_chars", "restore_camera", "run_app",
           "thumbnail"]
