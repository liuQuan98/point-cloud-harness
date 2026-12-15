"""GUI replay of a shipped sample: the synthetic sample's recorded run plays back (scene rebuilt from
``synthetic:boxes3``) and, once the replay reaches the end, the outcome panel shows the sample's reference verdict
from ``expected.json`` (display only). Stand-in gui widgets and the shared offscreen Open3D scene; no network."""

from __future__ import annotations

import pytest
from gui_helpers import REPO, egl_available, shared_offscreen

RUN = REPO / "samples" / "synthetic_boxes" / "run"


@pytest.mark.skipif(not egl_available(), reason="no headless EGL for Open3D OffscreenRenderer here")
def test_sample_replay_shows_the_reference_verdict():
    from test_gui_app import _fake_gui

    from pcharness.gui import app as app_mod
    from pcharness.gui.controller import GuiConfig, MainThreadQueue

    g, _ = _fake_gui()
    app = app_mod.GuiApp(GuiConfig(scene="auto"), str(RUN), gui=g, post=MainThreadQueue(),
                         scene=shared_offscreen().scene)
    assert app.store is not None and app.scene_warning is None
    assert app.model.finished
    app._refresh_outcome()
    assert app.lbl_verdict.visible
    assert app.lbl_verdict.text.startswith("Reference: Correct"), app.lbl_verdict.text
