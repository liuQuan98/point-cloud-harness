"""Helpers for the GUI tests: engines (fakes or the real stack on synthetic fixtures), scripted MockLLMs and a
controller driven from the test thread. No network, no display, no LLMClient."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from pcharness.agent import Agent, ImageRetention, PromptConfig, ScriptPolicy
from pcharness.agent.backends import run_budget
from pcharness.gui.controller import GuiConfig, MainThreadQueue, SessionController
from pcharness.llm import MockLLM, MockReply

REPO = Path(__file__).resolve().parents[2]

PICK = 'select.pick {"render_id":"r:1","pixel":[320,240]}'
SAVE = 'select.save {"source":"prev:1","name":"seed"}'
FINAL = ('answer.final {"answer":"the seed point","grounding":[{"handle":"sel:1","role":"target"}],'
         '"confidence":0.5,"limitations":"mock"}')


class Clock:
    """Deterministic clock (seconds): 0.001, 0.002, ..."""

    def __init__(self) -> None:
        self.n = 0

    def __call__(self) -> float:
        self.n += 1
        return self.n / 1000.0


def fake_engine(cfg: GuiConfig, mode: str, policy: Any, run_dir: str | None) -> Any:
    """Engine factory over the fakes (deterministic clock)."""
    from pcharness.runtime import Engine
    from pcharness.runtime.fakes import FakeRegistry
    from pcharness.testing.fakes import FakeRenderer, FakeScene, FakeStore

    return Engine(FakeStore(FakeScene(seed=0)), FakeRenderer(), FakeRegistry(), Path(run_dir), track=cfg.track,
                  edit=cfg.edit, approval_policy=policy, run_id=Path(run_dir).name, clock=Clock(),
                  stale_observation="error" if mode == "agent" else "warn")


def real_engine(fixture: str):
    """Engine factory over the real stack (SceneStore + CPU Renderer + tools) on a synthetic fixture."""
    def factory(cfg: GuiConfig, mode: str, policy: Any, run_dir: str | None) -> Any:
        from pcharness.render import Renderer
        from pcharness.runtime import Engine
        from pcharness.scene import SceneStore, fixtures
        from pcharness.tools import ToolRegistry

        return Engine(SceneStore(fixtures.make(fixture), seed=0), Renderer(), ToolRegistry.default(cfg.track, cfg.edit),
                      Path(run_dir), track=cfg.track, edit=cfg.edit, approval_policy=policy,
                      run_id=Path(run_dir).name, clock=Clock(),
                      stale_observation="error" if mode == "agent" else "warn")
    return factory


def script_llm(lines: list[Any], max_requests: int = 10, max_images: int = 12):
    """LLM factory: ScriptPolicy lines (``str``) or ``MockReply`` items whose text is a ScriptPolicy line."""
    def factory(cfg: GuiConfig) -> MockLLM:
        pol = ScriptPolicy([])
        items = list(lines)

        def fn(messages):
            if not items:
                return None
            it = items.pop(0)
            if isinstance(it, MockReply):
                return MockReply(**{**it.__dict__, "text": pol.reply(it.text, messages) if it.text else it.text})
            return pol.reply(it, messages)
        return MockLLM(fn, budget=run_budget(cfg.max_requests, cfg.max_images), max_attempts=1)
    return factory


def controller(run_dir: Path, lines: list[Any] | None = None, *, engine=fake_engine, **cfg_kw: Any):
    """(SessionController, MainThreadQueue) with a scripted LLM (or none)."""
    q = MainThreadQueue()
    cfg = GuiConfig(scene="fake", llm="mock:script" if lines is not None else None, run_dir=str(run_dir),
                    **cfg_kw)
    ctl = SessionController(cfg, q, engine_factory=engine,
                            llm_factory=script_llm(lines, cfg.max_requests, cfg.max_images) if lines is not None
                            else None)
    return ctl, q


def wait_for(pred, q: MainThreadQueue | None = None, timeout: float = 30.0) -> bool:
    """Pump the main-thread queue until ``pred()`` is true (False on timeout)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if q is not None:
            q.pump()
        if pred():
            return True
        time.sleep(0.005)
    if q is not None:
        q.pump()
    return bool(pred())


def agent_episode(run_dir: Path, engine_factory, lines: list[str], *, track: str = "T1", edit: bool = False,
                  max_requests: int = 10, policy: Any = None, task: str = "find something") -> Any:
    """Run one MockLLM episode directly through the Agent (no GUI); returns the engine (closed)."""
    from pcharness.runtime import AutoApprove

    cfg = GuiConfig(scene="x", track=track, edit=edit)
    eng = engine_factory(cfg, "agent", policy or AutoApprove(), str(run_dir))
    llm = MockLLM(ScriptPolicy(lines), budget=run_budget(max_requests, 12), max_attempts=1)
    Agent(eng, llm, PromptConfig(), ImageRetention(keep_last=3)).run(task, max_requests)
    eng.close()
    return eng


@lru_cache(maxsize=1)
def egl_available() -> bool:
    """Whether an Open3D ``OffscreenRenderer`` works headless here (probed in a subprocess, since a failing EGL
    setup can abort the process)."""
    code = ("import open3d.visualization.rendering as R, numpy as np; r = R.OffscreenRenderer(32, 24); "
            "print(np.asarray(r.render_to_image()).shape)")
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                             env={**os.environ, "EGL_PLATFORM": "surfaceless"})
    except (subprocess.TimeoutExpired, OSError):
        return False
    return out.returncode == 0 and "(24, 32" in out.stdout


_OFFSCREEN: dict = {}


def shared_offscreen():
    """The one 640x478 Open3D ``OffscreenRenderer`` of this test process, with its scene cleared. Open3D 0.18 can
    abort at interpreter exit when several OffscreenRenderers (Filament engines) were created in one process, so
    every GUI test shares this one."""
    import open3d.visualization.rendering as R

    if "r" not in _OFFSCREEN:
        _OFFSCREEN["r"] = R.OffscreenRenderer(640, 478)
    r = _OFFSCREEN["r"]
    r.scene.clear_geometry()
    return r


def scripted_run(run_dir: Path, lines: list[str], *, fixture: str = "boxes3", scene: Any = None, mask3d: Any = None,
                 scene_info: dict[str, Any] | None = None, config: dict[str, Any] | None = None,
                 task: str = "How far apart are the blue box and the red box?", max_requests: int = 4) -> Path:
    """One MockLLM agent episode on the real stack (SceneStore + CPU Renderer + T1 tools, optionally with a Mask3D
    source), written to ``run_dir`` like a batch run: ``run.json`` carries ``scene_info`` (e.g. ``initial_transform``)
    and ``config``. ``scene`` (default ``fixtures.make(fixture)``) is the geometry the run starts from."""
    from pcharness.render import Renderer
    from pcharness.runtime import AutoDeny, Engine
    from pcharness.scene import SceneStore, fixtures
    from pcharness.tools import ToolRegistry

    sc = scene if scene is not None else fixtures.make(fixture)
    eng = Engine(SceneStore(sc, seed=0), Renderer(), ToolRegistry("T1", False, mask3d=mask3d), Path(run_dir),
                 track="T1", edit=False, approval_policy=AutoDeny(), run_id=Path(run_dir).name, clock=Clock(),
                 stale_observation="error", config=dict(config or {}), scene_info=scene_info)
    llm = MockLLM(ScriptPolicy(lines), budget=run_budget(max_requests, None), max_attempts=1)
    Agent(eng, llm, PromptConfig(), ImageRetention(keep_last=3)).run(task, max_requests)
    eng.close()
    return Path(run_dir)
