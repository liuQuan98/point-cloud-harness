"""The evaluator (``pcharness/eval``) is removable: with it hidden as if the folder were deleted, every core module
imports, the CLI runs a mock ``pch run`` episode, and the GUI app builds (stand-in widgets) with its ground-truth
toggle hidden and without starting the evaluator bridge process.

Hiding: :mod:`pcharness.testing.hide_eval` (``find_spec`` returns None, ``import`` raises ``ModuleNotFoundError``).
The import and CLI checks run in a fresh interpreter that hides the evaluator before importing anything else, so
lazy imports are caught too; the GUI check runs in this process (it needs the shared Open3D offscreen scene), with
every child process start checked for the evaluator's module name. ``tests/test_import_rules.py`` is the static
counterpart (no core module imports ``pcharness.eval``).
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from pcharness.testing.hide_eval import EVAL_PACKAGE, hidden_evaluator

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "pcharness"
sys.path.insert(0, str(REPO / "tests" / "gui"))

#: Core packages: everything under pcharness/ except the evaluator.
CORE = ("agent", "cli", "contracts", "data", "gui", "llm", "render", "runtime", "scene", "segment", "testing", "tools")

SCRIPT = ['view.preset {"preset":"top"}', 'candidate.propose {"scale":"coarse"}',
          'answer.final {"answer":"not sure","grounding":[],"confidence":0.1,"limitations":"mock episode"}']


def core_modules() -> list[str]:
    """Dotted names of every core module (``pcharness`` itself included)."""
    names = ["pcharness"]
    for path in sorted(PKG.rglob("*.py")):
        rel = path.relative_to(REPO).with_suffix("")
        if rel.parts[1] == "eval" or "__pycache__" in rel.parts or rel.parts[-1] == "__main__":
            continue  # (``__main__`` runs the CLI; ``pcharness.cli`` covers it)
        assert rel.parts[1] in CORE or len(rel.parts) == 2, f"unknown package {rel.parts[1]}: add it to CORE"
        parts = list(rel.parts[:-1] if rel.parts[-1] == "__init__" else rel.parts)
        names.append(".".join(parts))
    return sorted(set(names))


def _hidden_python(code: str, timeout: float = 600) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter in which the evaluator is hidden before anything else is imported."""
    boot = "from pcharness.testing.hide_eval import hide; hide()\n"
    env = {**os.environ, "PYTHONPATH": str(REPO), "EGL_PLATFORM": "surfaceless"}
    env.pop("PCH_LIVE_API", None)
    return subprocess.run([sys.executable, "-c", boot + code], capture_output=True, text=True, cwd=REPO, env=env,
                          timeout=timeout)


def test_hiding_looks_like_deletion():
    present = importlib.util.find_spec(EVAL_PACKAGE) is not None   # False under PCH_HIDE_EVAL=1
    with hidden_evaluator():
        assert importlib.util.find_spec(EVAL_PACKAGE) is None
        with pytest.raises(ModuleNotFoundError):
            __import__(EVAL_PACKAGE + ".tasks")
        from pcharness.gui.truth import TruthError, _bridge, evaluator_available

        assert not evaluator_available()
        with pytest.raises(TruthError, match="not installed"):
            _bridge(["truth"], timeout=5)
    assert (importlib.util.find_spec(EVAL_PACKAGE) is not None) == present  # restored


def test_every_core_module_imports_without_the_evaluator():
    mods = core_modules()
    assert len(mods) > 100 and "pcharness.gui.app" in mods and not any(m.startswith(EVAL_PACKAGE) for m in mods)
    code = ("import importlib, json, sys\n"
            f"mods = {mods!r}\n"
            "failed = {}\n"
            "for m in mods:\n"
            "    try:\n"
            "        importlib.import_module(m)\n"
            "    except BaseException as e:\n"
            "        failed[m] = repr(e)\n"
            f"leaked = sorted(n for n in sys.modules if n == {EVAL_PACKAGE!r} or n.startswith({EVAL_PACKAGE + '.'!r}))\n"
            "print('RESULT ' + json.dumps({'failed': failed, 'leaked': leaked, 'n': len(mods)}))\n")
    out = _hidden_python(code)
    assert out.returncode == 0, out.stderr[-2000:]
    res = json.loads(next(x for x in out.stdout.splitlines() if x.startswith("RESULT "))[len("RESULT "):])
    assert res["failed"] == {} and res["leaked"] == [] and res["n"] == len(mods), res


def test_mock_pch_run_without_the_evaluator(run_dir):
    script = run_dir / "mock.txt"
    script.write_text("\n".join(SCRIPT) + "\n", encoding="utf-8")
    run = run_dir / "run"
    code = ("import sys\n"
            "import pcharness.llm.client as client\n"
            "def boom(*a, **k):\n"
            "    raise AssertionError('no live LLM client')\n"
            "client.LLMClient.__init__ = boom\n"
            "from pcharness.cli.main import main\n"
            f"rc = main(['run', '--scene', 'synthetic:boxes3', '--track', 'T1', '--task', 'what is on the floor?',\n"
            f"           '--llm', 'mock:{script.as_posix()}', '--run-dir', '{run.as_posix()}'])\n"
            f"assert not any(n == {EVAL_PACKAGE!r} or n.startswith({EVAL_PACKAGE + '.'!r}) for n in sys.modules)\n"
            "sys.exit(rc)\n")
    out = _hidden_python(code)
    assert out.returncode == 0, (out.returncode, out.stderr[-2000:])
    events = [json.loads(x) for x in (run / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e["type"] == "run_finished" for e in events)
    tools = [e["payload"].get("tool") for e in events if e["type"] == "action_started"]
    assert tools == ["view.preset", "candidate.propose", "answer.final"], tools
    assert json.loads((run / "run.json").read_text(encoding="utf-8"))["outcome"]["outcome"] == "answer"
    assert json.loads((run / "artifacts" / "answer.json").read_text(encoding="utf-8"))["answer"] == "not sure"


def _gui_app(run_dir: Path, tasks: Path, private: Path):
    """Build the GUI app (stand-in widgets, shared offscreen scene) for an evaluation task with GT paths given."""
    from gui_helpers import real_engine, script_llm, shared_offscreen
    from test_gui_app import _fake_gui

    from pcharness.gui import app as app_mod
    from pcharness.gui.controller import GuiConfig, MainThreadQueue, SessionController
    from pcharness.scene import SceneStore, fixtures

    g, window = _fake_gui()
    q = MainThreadQueue()
    off = shared_offscreen()
    cfg = GuiConfig(scene="synthetic:boxes3", llm="mock:x", task="how far apart are the boxes?",
                    task_id="synthetic-distance-a484eac5c20d", run_dir=str(run_dir / "run"))
    orig = SessionController.__init__

    def patched(self, c, post, **kw):
        orig(self, c, post, engine_factory=real_engine("boxes3"),
             llm_factory=script_llm([SCRIPT[0], SCRIPT[2]]), **kw)
    SessionController.__init__ = patched
    try:
        app = app_mod.GuiApp(cfg, gui=g, post=q, scene=off.scene, store=SceneStore(fixtures.make("boxes3"), seed=0),
                             task_file=str(tasks), private_dir=str(private))
    finally:
        SessionController.__init__ = orig
    window.callbacks["set_on_layout"](None)
    return app, q


def _close(app) -> None:
    """Close the app's controller and wait for its worker thread (a daemon thread still alive at interpreter exit
    can crash Open3D's teardown)."""
    app.controller.close()
    if app.controller._worker is not None:
        app.controller._worker.join(5)


def test_gui_app_builds_and_hides_the_ground_truth_toggle(run_dir, monkeypatch):
    from gui_helpers import egl_available, wait_for

    if not egl_available():
        pytest.skip("no headless EGL for Open3D OffscreenRenderer here")
    tasks, private = run_dir / "tasks.jsonl", run_dir / "private"   # paths only: never opened without the evaluator
    tasks.write_text("", encoding="utf-8")
    private.mkdir()
    # control: with the evaluator present, the same settings show the toggle (skipped under PCH_HIDE_EVAL=1)
    if importlib.util.find_spec(EVAL_PACKAGE) is not None:
        app, _ = _gui_app(run_dir / "with", tasks, private)
        assert app.chk_gt.visible
        _close(app)

    started: list[list[str]] = []
    real_popen = subprocess.Popen

    class GuardedPopen(real_popen):  # every child process start in the GUI path is checked
        def __init__(self, args, *a, **k):
            argv = [str(x) for x in (args if isinstance(args, (list, tuple)) else [args])]
            started.append(argv)
            assert not any(EVAL_PACKAGE in x for x in argv), f"evaluator process started: {argv}"
            super().__init__(args, *a, **k)
    monkeypatch.setattr(subprocess, "Popen", GuardedPopen)
    with hidden_evaluator():
        app, q = _gui_app(run_dir / "without", tasks, private)
        assert not app.chk_gt.visible and not app._gt_available()
        app.chk_gt.checked = True          # even if toggled somehow: nothing loads, nothing errors
        app._toggle_gt(True)
        app._load_truth(wait=True)
        assert app.truth is None and not app.lbl_gt.visible
        app._run()
        assert wait_for(lambda: app.controller.model.finished and not app.controller.busy, q)
        app._refresh()
        app._request_verdict(wait=True)
        assert app.verdict is None and app.model.outcome["outcome"] == "answer"
        _close(app)
        assert not any(n == EVAL_PACKAGE or n.startswith(EVAL_PACKAGE + ".") for n in sys.modules)
    assert not any(EVAL_PACKAGE in x for argv in started for x in argv)
