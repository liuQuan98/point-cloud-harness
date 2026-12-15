"""Thin Open3D GUI layer, without a display.

- Importing the app and ``pch gui --help`` never loads ``open3d.visualization.gui``; ``pch gui`` refuses cleanly
  without a display (Open3D would exit the process).
- A smoke run of :class:`GuiApp` against stand-in widgets (recording every attribute it touches) and a **real**
  Open3D scene (``OffscreenRenderer``): a MockLLM episode with an approval, both Agent-view modes, a trail click and
  a Ctrl+click hint. Every widget attribute the app used must exist on the real ``open3d.visualization.gui`` class.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types

import numpy as np
import pytest
from gui_helpers import REPO, egl_available, real_engine, script_llm, shared_offscreen, wait_for

from pcharness.gui.app import agent_view_layout, display_problem, letterbox


def test_app_import_is_lazy_and_help_works():
    code = ("import sys, pcharness.gui.app, pcharness.cli.main as m; rc = m.main(['gui', '--help']); "
            "print('LOADED' if 'open3d.visualization.gui' in sys.modules else 'LAZY')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "LAZY" in out.stdout and "--replay" in out.stdout and "--llm" in out.stdout


def test_pch_gui_refuses_without_display(run_dir):
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
    out = subprocess.run([sys.executable, "-m", "pcharness.cli", "gui", "--scene", "fake"], capture_output=True,
                         text=True, cwd=REPO, env=env, timeout=120)
    if sys.platform.startswith("linux"):
        assert out.returncode == 1 and "no display" in out.stderr
    out = subprocess.run([sys.executable, "-m", "pcharness.cli", "gui"], capture_output=True, text=True, cwd=REPO,
                         env=env, timeout=120)
    assert out.returncode == 1 and "--scene is required" in out.stderr
    out = subprocess.run([sys.executable, "-m", "pcharness.cli", "gui", "--replay", str(run_dir)],
                         capture_output=True, text=True, cwd=REPO, env=env, timeout=120)
    assert out.returncode == 1 and "no events.jsonl" in out.stderr


def test_display_problem(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert "no display" in display_problem()
    monkeypatch.setenv("DISPLAY", ":0")
    assert display_problem() is None
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delenv("DISPLAY")
    assert display_problem() is None


def test_letterbox_fills_viewport():
    """Scale to fit (non-integer allowed), centred; the limiting dimension is filled exactly."""
    assert letterbox((0, 0, 1000, 600)) == (98, 0, 803, 600)          # wide: full height (was 640x478 at 1x)
    assert letterbox((0, 0, 1400, 1000)) == (30, 0, 1339, 1000)       # wide: full height (was 1280x956 at 2x)
    assert letterbox((0, 0, 1056, 960)) == (0, 85, 1056, 789)         # the default window's viewport: full width
    assert letterbox((10, 20, 320, 400)) == (10, 100, 320, 239)       # tall: full width, centred vertically
    assert letterbox((0, 0, 640, 478)) == (0, 0, 640, 478)            # exact 1x
    assert letterbox((0, 0, 1280, 956)) == (0, 0, 1280, 956)          # exact 2x


@pytest.mark.parametrize("area", [(0, 0, 1056, 960), (0, 0, 1000, 600), (5, 7, 3000, 500), (0, 0, 300, 2000),
                                  (100, 30, 641, 478), (0, 0, 640, 479), (0, 0, 1280, 956), (12, 34, 1, 1),
                                  (0, 0, 2560, 1369), (0, 0, 777, 333)])
def test_agent_view_layout_tiles_viewport(area):
    """Image rect + margins tile the viewport exactly (no gap, no overlap); the image keeps 640:478 within a pixel,
    is centred, and fills the limiting dimension (very wide and very tall windows included)."""
    ax, ay, aw, ah = area
    (x, y, w, h), margins = agent_view_layout(area)
    assert ax <= x and ay <= y and x + w <= ax + aw and y + h <= ay + ah
    assert w == aw or h == ah                                           # fills one dimension completely
    if w == aw:
        assert abs(h - aw * 478 / 640) <= 0.5 + 1e-9 or h == ah
    else:
        assert abs(w - ah * 640 / 478) <= 0.5 + 1e-9
    assert abs((x - ax) - (ax + aw - x - w)) <= 1 and abs((y - ay) - (ay + ah - y - h)) <= 1   # centred
    cover = np.zeros((ah, aw), dtype=np.int32)
    for rx, ry, rw, rh in [(x, y, w, h), *margins]:
        assert rw > 0 and rh > 0
        cover[ry - ay:ry - ay + rh, rx - ax:rx - ax + rw] += 1
    assert (cover == 1).all()
    assert len(margins) <= 2          # 1 when the leftover is a single odd pixel
    # a non-standard record size uses its own aspect
    (x2, y2, w2, h2), _ = agent_view_layout(area, 400, 400)
    assert w2 == aw or h2 == ah


# ------------------------------------------------------------------------------------------------ stand-in gui

class _Rect:
    def __init__(self, x=0, y=0, width=0, height=0):
        self.x, self.y, self.width, self.height = int(x), int(y), int(width), int(height)


USED: set[tuple[str, str]] = set()


def _get(w, key):
    """Read a stand-in widget's state without recording it as an attribute the app used."""
    return object.__getattribute__(w, "_d")[key]


def _widget_class(name: str):
    class W:
        def __init__(self, *a, **k):
            d = {"frame": _Rect(0, 0, 640, 478), "visible": True, "enabled": True, "callbacks": {}, "children": [],
                 "items": [], "selected_index": -1, "text_value": "", "checked": False, "is_on": False,
                 "int_value": 0, "text": a[0] if a and isinstance(a[0], str) else "", "labels": [],
                 "center_of_rotation": np.zeros(3, dtype=np.float32)}
            if name == "ImageWidget":
                d["ui_image"] = _widget_class("UIImage")()
            object.__setattr__(self, "_d", d)

        def __getattr__(self, attr):
            USED.add((name, attr))
            d = object.__getattribute__(self, "_d")
            if attr.startswith("set_on_"):
                return lambda fn: d["callbacks"].__setitem__(attr, fn)
            if attr in d:
                return d[attr]
            if attr == "add_child":
                return lambda w: d["children"].append(w)
            if attr == "set_items":
                return lambda items: d.__setitem__("items", list(items))
            if attr == "add_3d_label":
                def add(pos, text):
                    lab = _widget_class("Label3D")()
                    lab._d.update(position=pos, text=text)
                    d["labels"].append(lab)
                    return lab
                return add
            if attr == "remove_3d_label":
                return lambda lab: d["labels"].remove(lab)
            if attr == "setup_camera":
                def setup(fov, bbox, center):
                    lo, hi = np.asarray(bbox.get_min_bound()), np.asarray(bbox.get_max_bound())
                    c = d["scene"].camera
                    import open3d.visualization.rendering as R

                    c.set_projection(fov, d["frame"].width / d["frame"].height, 0.05, 500.0, R.Camera.FovType.Vertical)
                    c.look_at(list(center), list(center + (hi - lo) * np.array([-0.8, -1.2, 1.0])), [0, 0, 1])
                    d["center_of_rotation"] = np.asarray(center, dtype=np.float32)
                return setup
            return lambda *a, **k: None

        def __setattr__(self, attr, value):
            USED.add((name, attr))
            object.__getattribute__(self, "_d")[attr] = value

    W.__name__ = name
    return W


class _Window:
    def __init__(self):
        self.content_rect = _Rect(0, 0, 1600, 960)
        self.theme = types.SimpleNamespace(font_size=16)
        self.renderer = None
        self.children = []
        self.callbacks = {}

    def __getattr__(self, attr):
        USED.add(("Window", attr))
        if attr.startswith("set_on_"):
            return lambda fn: self.callbacks.__setitem__(attr, fn)
        if attr == "add_child":
            return self.children.append
        return lambda *a, **k: None


def _fake_gui():
    import open3d.visualization.gui as real

    names = ["SceneWidget", "ImageWidget", "Label", "Vert", "Horiz", "ScrollableVert", "Button", "Combobox",
             "Checkbox", "ListView", "TextEdit", "Slider", "CollapsableVert"]
    g = types.SimpleNamespace(**{n: _widget_class(n) for n in names})
    g.Slider.INT = real.Slider.INT
    g.UIImage = real.UIImage
    g.Rect = _Rect
    g.Margins = lambda *a: tuple(a)
    g.Color = lambda *a: tuple(a)
    g.MouseEvent = real.MouseEvent
    g.KeyModifier = real.KeyModifier
    g.Widget = real.Widget
    g.KeyEvent = real.KeyEvent
    g.KeyName = real.KeyName
    g.FontDescription = real.FontDescription
    g.FontStyle = real.FontStyle
    window = _Window()
    fonts = []
    g.Application = types.SimpleNamespace(instance=types.SimpleNamespace(
        create_window=lambda *a: window, add_font=lambda fd: fonts.append(fd) or len(fonts)))
    return g, window


class _Mouse:
    def __init__(self, type_, x, y, ctrl=False):
        import open3d.visualization.gui as real

        self.type, self.x, self.y, self._ctrl, self._real = type_, x, y, ctrl, real

    def is_modifier_down(self, mod):
        return self._ctrl and mod == self._real.KeyModifier.CTRL


@pytest.mark.skipif(not egl_available(), reason="no headless EGL for Open3D OffscreenRenderer here")
def test_gui_app_smoke_against_real_open3d_scene(run_dir):
    import open3d.visualization.gui as real

    from pcharness.gui import app as app_mod
    from pcharness.gui.controller import GuiConfig, MainThreadQueue, SessionController
    from pcharness.gui.locked3d import LOCKED_GEOMETRY
    from pcharness.gui.viz import SCENE_GEOMETRY
    from pcharness.scene import SceneStore, fixtures

    USED.clear()
    g, window = _fake_gui()
    q = MainThreadQueue()
    off = shared_offscreen()
    lines = ['select.pick {"render_id":"r:1","pixel":[320,239],"radius_px":8}', 'select.save {"source":"prev:1",'
             '"name":"seed"}', 'view.orbit {"d_yaw_deg":60}', 'edit.transform {"handle":"sel:1","translate":[0.1,0,0]}',
             'answer.final {"answer":"moved","grounding":[{"handle":"sel:1","role":"target"}],"confidence":0.5,'
             '"limitations":"t"}']
    cfg = GuiConfig(scene="synthetic:boxes3", llm="mock:x", edit=True, task="move the box", run_dir=str(run_dir))
    orig_init = SessionController.__init__

    def patched(self, c, post, **kw):  # inject the test engine and scripted LLM into the app's controller
        orig_init(self, c, post, engine_factory=real_engine("boxes3"), llm_factory=script_llm(lines), **kw)
    SessionController.__init__ = patched
    try:
        app = app_mod.GuiApp(cfg, gui=g, post=q, scene=off.scene, store=SceneStore(fixtures.make("boxes3"), seed=0))
    finally:
        SessionController.__init__ = orig_init
    window.callbacks["set_on_layout"](None)
    assert app.btn["run"].enabled and not app.btn["approve"].enabled and off.scene.has_geometry(SCENE_GEOMETRY)
    # nothing to show -> no overlay widget over the white 3D view (each would draw a dark ImGui box)
    assert not app.legend.visible and not app.banner.visible and not app.image.visible
    assert not any(mw.visible for mw in app.mattes)
    assert app.legend.background_color == app_mod.OVERLAY_BG and app.banner.background_color == app_mod.OVERLAY_BG
    app._run()
    assert wait_for(lambda: app.controller.model.pending_approval is not None, q)
    assert window.callbacks["set_on_tick_event"]()  # the tick refreshes the widgets after model changes
    assert app.approval_box.visible and app.btn["approve"].enabled and "points.transform" not in app.lbl_approval.text
    assert app.lbl_approval.text.startswith("The agent asks to MOVE sel:1 ('seed', ")
    assert "0.10 m along +x (world frame)" in app.lbl_approval.text.replace("\n", " ")
    assert "dataset files are never changed" in app.lbl_approval.text.replace("\n", " ")
    assert '"translate"' in app.lbl_approval_raw.text  # raw payload only behind the details expander
    assert app.chk_ask.checked and app.lbl_task.text.startswith("TASK: move the box")
    # one line per step, cut to the panel width with "..."; the full sentence is in the model / card detail
    assert app._line_chars == app_mod.panel_chars(1600 - 1056, 16) == 57
    assert any("waiting for your approval" in x for x in app.model.card_lines())
    items = _get(app.lst_cards, "items")
    assert all(len(x) <= 57 and x.isascii() for x in items) and any(x.endswith("...") for x in items)
    app.lst_cards.selected_index = len(items) - 1
    app._on_card_selected("", False)
    assert "waiting for your approval" in " ".join(app.lbl_card.text.split("\n"))
    assert all(len(x) <= 57 for x in app.lbl_card.text.split("\n"))
    app.chk_follow.checked = True
    app._set_follow(True)
    # the agent layer is drawn and follows the agent camera
    assert any(n.startswith("pch_agent_glyph") for n in app.layer.names) and _get(app.widget3d, "labels")
    app._toggle_flag("trail", True)
    assert any(n.startswith("pch_agent_trail") for n in app.layer.names)
    app._decide(True)
    assert wait_for(lambda: app.controller.model.finished and not app.controller.busy, q)
    app._refresh()
    m = app.model
    assert m.outcome["outcome"] == "answer" and _get(app.lst_cards, "items") and _get(app.lst_chat, "items")
    assert not app.approval_box.visible and not app.btn["run"].enabled
    assert any("ANSWER: moved" in line for line in _get(app.lst_chat, "items"))
    # plain-English timeline; outcome panel (FINISHED, answer in large text, red grounding with a box, END marker)
    items = _get(app.lst_cards, "items")
    assert any("Moved sel:1 ('seed') 0.10 m along +x" in x for x in items) and not any("{" in x for x in items)
    # every text handed to an Open3D widget is ASCII (the GUI font draws "?" for the rest)
    texts = items + _get(app.lst_chat, "items") + [app.lbl_outcome.text, app.lbl_headline.text, app.lbl_card.text,
                                                   app.lbl_task.text, app.lbl_state.text, app.status]
    texts += [_get(lab, "text") for lab in _get(app.widget3d, "labels")]
    assert all(t.isascii() for t in texts), [t for t in texts if not t.isascii()]
    assert app.outcome_box.visible and app.lbl_banner.text == "FINISHED" and app.lbl_headline.text == "moved"
    flat = " ".join(app.lbl_outcome.text.split())
    assert "Grounding" in flat and "target: 'seed' (sel:1)" in flat, flat
    assert off.scene.has_geometry("pch_overlay_ground_points") and off.scene.has_geometry("pch_overlay_ground_box_0")
    assert off.scene.has_geometry("pch_agent_end") and off.scene.has_geometry("pch_agent_path")
    assert any(getattr(lab, "_d", {}).get("text") == "END" for lab in _get(app.widget3d, "labels"))
    assert not app.chk_gt.visible  # no private answers given
    # the highlight legend: readable rows (swatch + "sel:1 'seed'"), sized to its content at the bottom-left
    window.callbacks["set_on_layout"](None)
    assert app.legend.visible and _get(app.legend_rows[0][2], "text") == "sel:1 'seed'"
    assert app.legend_rows[0][0].visible and not app.legend_rows[1][0].visible
    lf = app.legend.frame
    assert lf.width < 1056 // 2 and lf.height < 3 * 16 and lf.y + lf.height <= 960
    app._toggle_flag("highlight", False)
    window.callbacks["set_on_layout"](None)
    assert not app.legend.visible
    app._toggle_flag("highlight", True)
    # glyph animation: the animator holds every pose; at rest after the run the glyph sits at the final pose
    assert app.animator.poses == m.poses and app._anim_fed == len(m.poses) >= 3
    app._anim_tick(app.clock() + 60.0)
    assert app._anim_pose == m.poses[-1]
    # +/- keys: human point size only
    class _Key:
        def __init__(self, key):
            self.type, self.key = real.KeyEvent.Type.DOWN, key
    assert app._on_key(_Key(real.KeyName.EQUALS)) == real.Widget.EventCallbackResult.CONSUMED
    assert app.psize.size == 3.0
    app._on_key(_Key(real.KeyName.MINUS))
    app._on_key(_Key(real.KeyName.MINUS))
    assert app.psize.size == 1.0 and app._on_key(_Key(real.KeyName.A)) == real.Widget.EventCallbackResult.IGNORED
    # follow latest: ON by default, the newest card is highlighted
    assert app.av.follow and app.chk_follow.checked and "Follow latest" == _get(app.chk_follow, "text")
    assert app.chk_follow.tooltip.startswith("ON: the timeline and the agent view jump")
    assert app.lst_cards.selected_index == len(m.cards) - 1
    # card selection shows thumbnails; clicking an older one turns follow off
    app.lst_cards.selected_index = list(m.cards).index("a:3")
    app._on_card_selected("", False)
    assert not app.av.follow and not app.chk_follow.checked and app.av.shown_card(m) == "a:3"
    assert app.thumbs[0].visible and app._thumb_paths[0][0] == m.cards["a:3"].images[0].render_id
    app._on_thumb_mouse(_Mouse(real.MouseEvent.Type.BUTTON_DOWN, 1, 1), 0)
    assert app.av.on and app.av.submode == "exact" and app.image.visible and not app.widget3d.visible
    assert app.banner.text.startswith(f"AGENT VIEW {app._thumb_paths[0][0]} (scene_rev 0)")
    assert "scene is now at scene_rev 1" in app.banner.text  # rendered before the approved edit
    assert not any(n for n in app.layer.names)  # glyph/frustum hidden in agent view
    window.callbacks["set_on_layout"](None)
    # the exact image fills the 3D viewport (1056 x 960 here) at 640:478, grey mattes cover the rest
    area = app._area()
    assert area == (0, 0, 1056, 960)
    f = app.image.frame
    assert (f.x, f.y, f.width, f.height) == (0, 85, 1056, 789)
    assert _get(app.image, "ui_image").scaling == real.UIImage.Scaling.ANY
    mats = [(mw.frame.x, mw.frame.y, mw.frame.width, mw.frame.height) for mw in app.mattes if mw.visible]
    assert mats == [(0, 0, 1056, 85), (0, 874, 1056, 86)]
    assert not app.legend.visible and app.banner.visible     # no legend over the agent's image
    bf = app.banner.frame
    assert bf.width < 1056 and "\n" in app.banner.text      # sized to its text; the stale note on line 2
    # locked 3D: computed on a helper thread, applied on the main thread
    saved_M = np.asarray(off.scene.camera.get_model_matrix()).copy()
    saved_cor = np.asarray(app.widget3d.center_of_rotation).copy()
    app._set_submode("locked")
    assert wait_for(lambda: off.scene.has_geometry(LOCKED_GEOMETRY), q)
    window.callbacks["set_on_layout"](None)
    f3 = app.widget3d.frame
    assert (f3.x, f3.y, f3.width, f3.height) == (0, 85, 1056, 789)    # same rect as the exact image
    window.callbacks["set_on_tick_event"]()
    # the camera equals the record: pose, projection, near/far; orbiting is about the record's target
    from pcharness.gui.locked3d import locked3d_params

    prm = locked3d_params(app.av.target(m)["record"])
    oc = off.scene.camera
    M = np.asarray(oc.get_model_matrix())
    assert np.allclose(M[:3, 3], prm.eye, atol=1e-4)
    fwd = -M[:3, 2]
    assert np.allclose(fwd, (np.subtract(prm.target, prm.eye)) / np.linalg.norm(np.subtract(prm.target, prm.eye)),
                       atol=1e-4)
    assert np.allclose(M[:3, 1], prm.up, atol=1e-4)
    assert oc.get_near() == pytest.approx(prm.near) and oc.get_far() == pytest.approx(prm.far)
    if prm.projection == "perspective":
        assert oc.get_field_of_view() == pytest.approx(prm.fov_v_deg, abs=1e-4)
        P = np.asarray(oc.get_projection_matrix())
        assert P[1, 1] / P[0, 0] == pytest.approx(640 / 478, rel=1e-5)
    assert np.allclose(app.widget3d.center_of_rotation, prm.target, atol=1e-5)
    img = np.asarray(off.render_to_image())
    assert img.shape == (478, 640, 3) and img.std() > 1
    app._toggle_agent_view()  # leave: human camera and orbit centre restored exactly
    assert not app.av.on and not off.scene.has_geometry(LOCKED_GEOMETRY) and app.widget3d.visible
    assert np.allclose(np.asarray(off.scene.camera.get_model_matrix()), saved_M, atol=1e-5)
    assert np.allclose(app.widget3d.center_of_rotation, saved_cor) and app.lock_sync.params is None
    window.callbacks["set_on_layout"](None)
    assert not any(mw.visible for mw in app.mattes) and app.widget3d.frame.width == 1056
    assert not app.banner.visible and app.legend.visible
    # trail click selects that step (click exactly on a projected trail eye)
    from pcharness.contracts import Camera
    from pcharness.render import cameras

    hc = app.human_camera()
    rid, cam = app_mod.trail_pairs(m)[0]
    uv, _, _ = cameras.project(hc, np.asarray([Camera.from_dict(cam).eye]))
    f = app.widget3d.frame
    app._on_mouse(_Mouse(real.MouseEvent.Type.BUTTON_DOWN, uv[0, 0] + f.x, uv[0, 1] + f.y))
    app._on_mouse(_Mouse(real.MouseEvent.Type.BUTTON_UP, uv[0, 0] + f.x, uv[0, 1] + f.y))
    assert app.av.selected == rid and app.av.shown_card(m) == m.card_for_render(rid).key
    assert app.lst_cards.selected_index == list(m.cards).index(m.card_for_render(rid).key)
    # ticking "Follow latest" again jumps back to the newest step
    app.chk_follow.checked = True
    app._set_follow(True)
    assert app.av.follow and app.av.selected is None and app.lst_cards.selected_index == len(m.cards) - 1
    assert app.av.target(m)["render_id"] == m.latest_render()
    # Ctrl+click hint on the live (edited) scene
    st = app.state()
    snap_cam = app.human_camera()
    from pcharness.gui.hints import snapshot_human_view

    ids = snapshot_human_view(st, snap_cam).ids
    ys, xs = np.nonzero(ids >= 0)
    x, y = int(xs[len(xs) // 2]), int(ys[len(ys) // 2])
    res = app._on_mouse(_Mouse(real.MouseEvent.Type.BUTTON_DOWN, x + f.x + 0.5, y + f.y + 0.5, ctrl=True))
    assert res == real.Widget.EventCallbackResult.CONSUMED
    assert wait_for(lambda: app.pending_hint is not None, q)
    assert int(app.pending_hint.point_ids[0]) == int(ids[y, x]) and off.scene.has_geometry("pch_hint_point")
    assert app.pending_hint.scene_rev == 1
    # "Verbose" OFF: only the plain sections; the step history in plain words without structured data
    import re

    from pcharness.gui.narrate import CODE_RE, HANDLE_RE
    from pcharness.gui.viewmodel import PLAIN_SECTIONS

    assert app.verbose and app.chk_verbose.checked
    # controls + playback bar sit right under the task header, above every section whose size changes while
    # running or scrubbing (outcome, ground truth, approval, timeline), so the buttons never move (user request)
    kids = _get(_get(app.panel, "children")[0], "children")
    ctrl = next(i for i, k in enumerate(kids) if app.btn["run"] in _get(k, "children"))
    assert kids[ctrl - 1] is app.lbl_taskinfo and kids[ctrl + 1] is app.play_box
    assert ctrl + 1 < kids.index(app.outcome_box) < kids.index(app.lst_cards)
    app._set_verbose(False)
    for name, widgets in app.section_widgets().items():
        assert name not in PLAIN_SECTIONS and all(not wd.visible for wd in widgets), name
    items = _get(app.lst_cards, "items")
    assert len(items) == len(m.cards)
    for x in items + app.lbl_card.text.split("\n") + app.lbl_headline.text.split("\n"):
        assert not HANDLE_RE.search(x) and "{" not in x and not CODE_RE.search(x) and not re.search(r"#\d", x), x
        assert not x.startswith("[") and x.isascii()
    assert any("Saved the preview as 'seed'" in x for x in items)
    assert app.outcome_box.visible and app.lbl_banner.text == "FINISHED" and app.play_box.visible
    assert app.btn["run"].visible is not False and app.btn["new"].visible is not False
    assert app.btn["agent_view"].visible is not False and app.chk_follow.visible is not False
    app._set_verbose(True)
    assert all(wd.visible for ws in app.section_widgets().values() for wd in ws)
    assert any(x.startswith("a:") for x in _get(app.lst_cards, "items"))
    # a finished live run can be stepped back and forward (display only), and New run leaves the playback
    assert app.play_box.visible and app.btn["step_back"].enabled and not app.btn["step_fwd"].enabled
    n_cards = len(m.cards)
    app._scrub_card(-1)
    assert app._review and app.replay is not None and len(app.model.cards) <= n_cards
    assert not app.outcome_box.visible and app.btn["step_fwd"].enabled and app.btn["new"].enabled
    assert not app.btn["run"].enabled and not app.btn["send"].enabled      # nothing can execute while playing back
    app._scrub_card(1)
    assert app.model.finished and app.outcome_box.visible
    app.controller.close()
    # every widget attribute the app touched exists on the real Open3D GUI class
    missing = sorted((c, a) for c, a in USED if not hasattr(getattr(real, c), a))
    assert missing == [], missing


@pytest.mark.skipif(not egl_available(), reason="no headless EGL for Open3D OffscreenRenderer here")
def test_gui_app_replay_mode(run_dir):
    from gui_helpers import agent_episode

    from pcharness.gui import app as app_mod
    from pcharness.gui.controller import GuiConfig
    from pcharness.scene import SceneStore, fixtures

    agent_episode(run_dir, real_engine("boxes3"), ['view.orbit {"d_yaw_deg":30}', 'view.preset {"preset":"front"}',
                                                   'answer.final {"answer":"x","grounding":[],"confidence":0.1,'
                                                   '"limitations":"t","abstain":true}'])
    g, window = _fake_gui()
    q = []
    off = shared_offscreen()
    now = [100.0]
    app = app_mod.GuiApp(GuiConfig(scene="auto"), str(run_dir), gui=g, post=q.append, scene=off.scene,
                         store=SceneStore(fixtures.make("boxes3"), seed=0), clock=lambda: now[0])
    n = len(app.replay.events)
    last = len(app.replay.steps()) - 1          # the slider runs over steps
    assert app.controller is None and app.sld.int_value == last and not app.btn["run"].enabled
    assert app.play_box.visible and app.lbl_step.text == f"step {last} of {last}"
    assert app.btn["step_back"].enabled and not app.btn["step_fwd"].enabled
    full = list(_get(app.lst_cards, "items"))
    assert app.outcome_box.visible and app.lbl_banner.text == "FINISHED" and app.lbl_headline.text.startswith(
        "The agent abstained: t")
    app._scrub_card(-1)
    assert app.replay.position < n and len(_get(app.lst_cards, "items")) <= len(full)
    app._on_scrub(0)
    assert _get(app.lst_cards, "items") == [] and not app.layer.names and not app.outcome_box.visible
    assert app.animator.poses == []
    # replay uses the same animator: stepping forward animates (speeding up while behind), backward jumps
    app._scrub_card(1)
    app._scrub_card(1)
    app._scrub_card(1)
    assert app.animator.busy and app.animator.speed >= 2.0 and app.animator.poses == app.model.poses
    now[0] = 200.0
    app._anim_tick()
    assert not app.animator.busy and app._anim_pose == app.model.poses[-1] and app.animator.speed == 1.0
    app._on_scrub(last)
    assert _get(app.lst_cards, "items") == full and app.replay.position == n
    # step back / forward: the same display state as scrubbing there; trail and outcome follow the step
    app._scrub_card(-1)
    back = (list(_get(app.lst_cards, "items")), app.av.target(app.model)["render_id"], len(app.model.trail),
            app.lst_cards.selected_index)
    assert not app.outcome_box.visible and app.btn["step_fwd"].enabled and app.lbl_step.text.startswith("step ")
    app._scrub_card(1)
    assert app.outcome_box.visible and _get(app.lst_cards, "items") == full
    app._scrub_card(-1)
    assert (list(_get(app.lst_cards, "items")), app.av.target(app.model)["render_id"], len(app.model.trail),
            app.lst_cards.selected_index) == back
    app._on_scrub(last)
    app._enter_agent_view("exact")
    assert app.av.on and app.banner.text.startswith("AGENT VIEW r:4")


def test_gui_replay_pick_spheres_and_question_header(run_dir):
    """Agent select.pick hits are drawn as red spheres up to the step shown; the plain header shows the recorded
    dataset question instead of the prompt, the verbose header the full prompt."""
    from gui_helpers import agent_episode

    from pcharness.gui import app as app_mod
    from pcharness.gui.controller import GuiConfig
    from pcharness.scene import SceneStore, fixtures

    agent_episode(run_dir, real_engine("boxes3"), ['select.pick {"render_id":"r:1","pixel":[320,240],"radius_px":16}',
                                                   'answer.final {"answer":"x","grounding":[],"confidence":0.1,'
                                                   '"limitations":"t","abstain":true}'],
                  task="FORMAT RULES ... Question: where is the box? Answer:")
    man = json.loads((run_dir / "run.json").read_text())
    man["config"]["question"] = "where is the box?"
    (run_dir / "run.json").write_text(json.dumps(man))
    g, window = _fake_gui()
    off = shared_offscreen()
    app = app_mod.GuiApp(GuiConfig(scene="auto"), str(run_dir), gui=g, post=[].append, scene=off.scene,
                         store=SceneStore(fixtures.make("boxes3"), seed=0), clock=lambda: 100.0)
    assert app.model.picks, "the scripted pick should hit a point of boxes3"
    app._update_agent_layer(force=True)
    assert off.scene.has_geometry("pch_agent_pick_0")
    app.verbose = False
    app._refresh_header()
    assert app.lbl_task.text.startswith("QUESTION: where is the box?")
    app.verbose = True
    app._refresh_header()
    assert app.lbl_task.text.startswith("TASK: FORMAT RULES")
    app._on_scrub(0)
    app._update_agent_layer(force=True)
    assert app.model.picks == [] and not off.scene.has_geometry("pch_agent_pick_0")
