"""The agent behind the CLI: ``pch run`` with an agent-safe task file, ``pch chat`` with human input, the demo script's
dry run. Offline only (mock/replay); constructing ``LLMClient`` is a failure."""

from __future__ import annotations

import io
import json

import pytest
from ag_helpers import FINAL, PICK, SAVE, TOP, events, observations

from pcharness.agent import load_task, task_from_dict
from pcharness.cli.main import main


@pytest.fixture(autouse=True)
def _no_live_llm(monkeypatch):
    import pcharness.llm.client as client

    def boom(*a, **k):
        raise AssertionError("LLMClient must not be constructed in agent CLI tests")
    monkeypatch.setattr(client.LLMClient, "__init__", boom)


TASK = {"budget": {"max_images": 12, "max_requests": 6}, "edit": False,
        "initial_views": [{"preset": "top", "projection": "ortho"}], "prompt": "Find the thing and ground it.",
        "scene_ref": {"adapter": "fake", "load_opts": {}, "scene_id": "x"}, "task_id": "synthetic-find-0123456789ab",
        "track": "T0"}


def _script(run_dir, lines):
    p = run_dir / "mock.txt"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_task_file_sets_prompt_track_views_budget(run_dir, capsys):
    tasks = run_dir / "tasks.jsonl"
    tasks.write_text(json.dumps(TASK) + "\n", encoding="utf-8")
    t = load_task(tasks, TASK["task_id"])
    assert (t.scene, t.track, t.max_requests, len(t.initial_views)) == ("fake:x", "T0", 6, 1)
    with pytest.raises(ValueError):
        task_from_dict({**TASK, "answer": 3})  # a private row is refused
    script = _script(run_dir, [PICK.replace("r:3", "r:1"), SAVE, FINAL])
    run = run_dir / "run"
    code = main(["run", "--scene", "fake", "--task-file", str(tasks), "--task-id", TASK["task_id"],
                 "--llm", f"mock:{script}", "--run-dir", str(run)])
    assert code == 0
    ev = events(run)
    started = next(e for e in ev if e["type"] == "run_started")["payload"]
    assert started["track"] == "T0" and started["task"] == TASK["prompt"]
    obs = observations(run)
    assert obs[0]["budget"]["requests_left"] == 6 and obs[1]["action_id"] == "a:1"  # one initial view only
    err = capsys.readouterr().err
    assert "task synthetic-find-0123456789ab" in err and "0 live calls" in err
    assert json.loads((run / "run.json").read_text())["config"]["task_id"] == TASK["task_id"]


def test_chat_task_then_human_input(run_dir, monkeypatch, capsys):
    script = _script(run_dir, [TOP, TOP, PICK.replace("r:3", "r:4"), SAVE, FINAL])
    stdin = io.StringIO("find the thing\nit is near the window\n:approve\n")
    monkeypatch.setattr("sys.stdin", stdin)
    run = run_dir / "chat"
    code = main(["chat", "--scene", "fake", "--llm", f"mock:{script}", "--run-dir", str(run)])
    assert code == 0
    ev = events(run)
    assert next(e for e in ev if e["type"] == "run_started")["payload"]["task"] == "find the thing"
    human = [e for e in ev if e["type"] == "human_input"]
    assert human and human[0]["payload"]["text"] == "it is near the window"
    delivered = [o for o in observations(run) if o.get("human_input")]
    assert delivered and delivered[0]["human_input"][0]["text"] == "it is near the window"


def test_chat_cancel(run_dir, monkeypatch):
    script = _script(run_dir, [TOP] * 3)
    monkeypatch.setattr("sys.stdin", io.StringIO("look around\n:cancel\n"))
    run = run_dir / "chat"
    code = main(["chat", "--scene", "fake", "--llm", f"mock:{script}", "--run-dir", str(run)])
    # the cancel may land before or after the 3-line script runs out
    assert code in (3, 4)
