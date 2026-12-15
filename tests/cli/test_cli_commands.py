"""CLI: manual mode (fakes and real engine), replay/contact sheet/HTML, run (offline), render, scenes.

No test makes an LLM call or constructs ``LLMClient``. Run dirs live under ``outputs/pytest/`` (``run_dir``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pcharness.cli.main import main
from pcharness.cli.session import exit_code, split_scene_id
from pcharness.runtime import RunReader
from pcharness.testing.golden import golden_actions_jsonl


def _write_lines(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _events(run: Path) -> list[dict]:
    return [json.loads(x) for x in (run / "events.jsonl").read_text().splitlines() if x.strip()]


def _obs(run: Path) -> list[dict]:
    return [e["payload"] for e in _events(run) if e["type"] == "observation"]


@pytest.fixture(autouse=True)
def _no_live_llm(monkeypatch):
    """Constructing the live client anywhere in these tests is a failure."""
    import pcharness.llm.client as client

    def boom(*a, **k):
        raise AssertionError("LLMClient must not be constructed in CLI tests")
    monkeypatch.setattr(client.LLMClient, "__init__", boom)


# ------------------------------------------------------------------------------------------------ manual, fakes
def test_manual_golden_actions_with_fakes(run_dir, capsys):
    raws = golden_actions_jsonl()
    acts = _write_lines(run_dir / "golden.jsonl", [json.dumps(r) for r in raws])
    run = run_dir / "run"
    code = main(["manual", "--scene", "fake", "--actions", str(acts), "--run-dir", str(run)])
    assert code in (0, 2)
    obs = _obs(run)
    assert obs[0]["observation_id"] == "o:0"
    # every golden action got an observation (manual mode never ends on repeated failure); a repeated identical
    # action_id returns the cached observation (a DUPLICATE_ACTION warning, no new observation event)
    dups = [e for e in _events(run) if e["type"] == "warning" and e["payload"].get("code") == "DUPLICATE_ACTION"]
    assert len(obs) + len(dups) == 1 + len(raws)
    out = capsys.readouterr().out
    assert "[o:0] initial ok" in out and "[run] finished" in out


def test_manual_scripted_fake_session_and_replay_identical(run_dir, capsys):
    acts = _write_lines(run_dir / "a.jsonl", [
        "# comment",
        'view.preset {"preset":"top"}',
        'select.pick {"render_id":"r:2","pixel":[320,240]}',
        '{"tool":"select.save","args":{"source":"prev:1","name":"seed"}}',
        ":ledger",
        ":renders",
        'edit.delete {"handle":"sel:1"}',            # non-interactive: denied by default
        ":approve",
        'edit.delete {"handle":"sel:1"}',            # scripted approval
        ":undo",
        '"not json"',
        'answer.final {"answer":"x","grounding":[{"handle":"sel:1","role":"target"}],"confidence":0.5,'
        '"limitations":"test"}',
        'view.preset {"preset":"top"}',               # ignored: the run has ended
    ])
    run = run_dir / "run"
    code = main(["manual", "--scene", "fake", "--edit", "--actions", str(acts), "--run-dir", str(run)])
    live = capsys.readouterr()
    assert code == 0
    o = _obs(run)
    by_status = [(x["observation_id"], x["status"], (x.get("error") or {}).get("code")) for x in o]
    assert by_status[4][2] == "APPROVAL_DENIED"
    assert by_status[5][1] == "ok" and o[5]["scene_rev"] == 1
    assert by_status[6][2] == "INVALID_JSON"
    assert by_status[-1][1] == "ok" and RunReader(run).outcome()["outcome"] == "answer"
    ev = _events(run)
    resolved = [e["payload"] for e in ev if e["type"] == "approval_resolved"]
    assert [r["approved"] for r in resolved] == [False, True]
    assert any(e["type"] == "human_input" and e["payload"]["kind"] == "commit" for e in ev)  # :undo
    assert '"handles"' in live.err and "sel:1" in live.err  # :ledger goes to stderr
    assert (run / "contact_sheet.png").exists()
    # replay reproduces the live printout exactly
    assert main(["replay", str(run)]) == 0
    assert capsys.readouterr().out == live.out


def test_manual_approve_all(run_dir):
    acts = _write_lines(run_dir / "a.jsonl", [
        'view.preset {"preset":"top"}', 'select.pick {"render_id":"r:2","pixel":[320,240]}',
        'select.save {"source":"prev:1","name":"s"}', 'edit.delete {"handle":"sel:1"}'])
    run = run_dir / "run"
    assert main(["manual", "--scene", "fake", "--edit", "--approve-all", "--actions", str(acts),
                 "--run-dir", str(run)]) == 2  # no answer.final -> no_answer
    assert _obs(run)[-1]["status"] == "ok" and _obs(run)[-1]["scene_rev"] == 1
    assert RunReader(run).outcome()["outcome"] == "no_answer"


def test_manual_json_mode_and_obs(run_dir, capsys):
    acts = _write_lines(run_dir / "a.jsonl", ['view.preset {"preset":"front"}', ":quit", 'view.preset {"preset":"top"}'])
    run = run_dir / "run"
    main(["manual", "--scene", "fake", "--json", "--obs", "--actions", str(acts), "--run-dir", str(run)])
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    events = [x for x in lines if "seq" in x]
    observations = [x for x in lines if "observation_id" in x and "seq" not in x]
    assert [e["seq"] for e in events] == list(range(len(events)))
    assert len(observations) == 2  # o:0 and the front view; :quit stopped the session


def test_manual_refuses_existing_run_dir(run_dir, capsys):
    run = run_dir / "run"
    acts = _write_lines(run_dir / "a.jsonl", [":quit"])
    assert main(["manual", "--scene", "fake", "--actions", str(acts), "--run-dir", str(run)]) == 2
    assert main(["manual", "--scene", "fake", "--actions", str(acts), "--run-dir", str(run)]) == 1
    assert "already holds a run" in capsys.readouterr().err


def test_manual_bad_scene(capsys):
    assert main(["manual", "--scene", "nocolon"]) == 1
    assert main(["manual", "--scene", "nosuchadapter:x"]) == 1
    assert split_scene_id("s3dis:Area_5/office_19") == ("s3dis", "Area_5/office_19")


# ------------------------------------------------------------------------------------------------ manual, real engine
def test_manual_real_engine_table_chairs(run_dir, capsys):
    acts = _write_lines(run_dir / "a.jsonl", [
        '{"protocol":"pch/1","action_id":"a:1","observation_id":"o:0","tool":"view.preset",'
        '"args":{"preset":"top","projection":"ortho"}}',
        'select.pick {"render_id":"r:2","pixel":[320,239],"radius_px":16}',
        'select.save {"source":"prev:1","name":"seed"}',
        ":approve",
        'edit.delete {"handle":"sel:1"}',
        'select.pick {"render_id":"r:2","pixel":[320,239]}',      # stale after the edit
        'view.preset {"preset":"oblique"}',
    ])
    run = run_dir / "run"
    code = main(["manual", "--scene", "synthetic:table_chairs", "--edit", "--actions", str(acts),
                 "--run-dir", str(run)])
    assert code == 2
    o = _obs(run)
    pick = o[2]
    assert pick["status"] == "ok" and pick["result"]["pick_status"] == "exact", pick
    # the picked point is the visible one at the hit pixel of the saved ID buffer
    ids = np.load(run / "renders" / "r0002_ids.npz")["ids"]
    assert pick["result"]["point_id"] in set(ids[223:256, 304:337].ravel().tolist())
    assert o[4]["scene_rev"] == 1  # :approve is a meta-command (no observation)
    assert o[5]["error"]["code"] == "STALE_RENDER"
    assert o[6]["status"] == "ok" and o[6]["images"]
    for r in RunReader(run).images():
        assert r.path.exists()
    assert (run / "contact_sheet.png").exists()


# ------------------------------------------------------------------------------------------------ replay
def test_replay_never_executes_and_writes_sheet_and_html(run_dir, monkeypatch, capsys):
    run = run_dir / "run"
    acts = _write_lines(run_dir / "a.jsonl", ['view.preset {"preset":"top"}', 'view.preset {"preset":"left"}'])
    main(["manual", "--scene", "fake", "--no-sheet", "--actions", str(acts), "--run-dir", str(run)])
    assert not (run / "contact_sheet.png").exists()
    capsys.readouterr()
    import pcharness.runtime.engine as engine_mod
    from pcharness.runtime.fakes import FakeRegistry

    def boom(*a, **k):
        raise AssertionError("replay must not construct an engine or run tools")
    monkeypatch.setattr(engine_mod.Engine, "__init__", boom)
    monkeypatch.setattr(FakeRegistry, "call", boom)
    before = (run / "events.jsonl").read_bytes()
    sheet, page = run_dir / "sheet.png", run_dir / "page" / "replay.html"
    assert main(["replay", str(run), "--quiet", "--sheet", str(sheet), "--html", str(page)]) == 2
    assert (run / "events.jsonl").read_bytes() == before
    from PIL import Image

    with Image.open(sheet) as im:
        assert im.width > 0 and im.height > 0
    n_images = len(list(RunReader(run).images()))
    assert n_images == 3
    text = page.read_text()
    assert text.count("<img ") == n_images and "../run/renders/r0001_clean.png" in text
    assert main(["replay", str(run), "--quiet", "--html", "--inline"]) == 2
    assert "data:image/png;base64," in (run / "replay.html").read_text()
    assert main(["replay", str(run_dir / "missing")]) == 1


# ------------------------------------------------------------------------------------------------ run / chat
# Run/chat drive pcharness.agent. o:0 is the top view and o:1 the oblique initial view, so the model's first
# reply answers o:1. Envelopes in mock scripts are verbatim; `TOOL {ARGS}` lines get the latest observation id.
def test_run_mock_episode_and_replay(run_dir, capsys):
    script = _write_lines(run_dir / "mock.txt", [
        '{"protocol":"pch/1","action_id":"a:1","observation_id":"o:1","tool":"view.preset","args":{"preset":"top"}}',
        "not json",
        '"```json\\n{\\"protocol\\":\\"pch/1\\",\\"action_id\\":\\"a:2\\",\\"observation_id\\":\\"o:3\\",'
        '\\"tool\\":\\"select.pick\\",\\"args\\":{\\"render_id\\":\\"r:3\\",\\"pixel\\":[320,240]}}\\n```"',
        '{"protocol":"pch/1","action_id":"a:3","observation_id":"o:4","tool":"select.save",'
        '"args":{"source":"prev:1","name":"s"}}',
        'answer.final {"answer":"x","grounding":[{"handle":"sel:1","role":"target"}],"confidence":0.5,'
        '"limitations":"mock"}',
    ])
    run = run_dir / "run"
    assert main(["run", "--scene", "fake", "--task", "t", "--llm", f"mock:{script}", "--run-dir", str(run)]) == 0
    live = capsys.readouterr().out
    ev = _events(run)
    assert sum(e["type"] == "llm_response" for e in ev) == 5
    assert "select.pick {\"render_id\":\"r:3\"" in live  # fenced reply shown with its args
    assert "INVALID_JSON" in live and "[run] finished FINISHED outcome=answer" in live
    assert main(["replay", str(run)]) == 0
    assert capsys.readouterr().out == live
    # the recorded replies replay to the same printout (apart from the run id)
    run2 = run_dir / "run2"
    assert main(["run", "--scene", "fake", "--task", "t", "--llm", f"replay:{run}", "--run-dir", str(run2)]) == 0
    again = capsys.readouterr().out
    assert again.replace("run2", "run") == live


def test_run_budget_and_refusals(run_dir, capsys, monkeypatch):
    script = _write_lines(run_dir / "mock.txt", ['view.preset {"preset":"top"}'] * 5)
    assert main(["run", "--scene", "fake", "--llm", f"mock:{script}", "--max-requests", "2",
                 "--run-dir", str(run_dir / "r")]) == 2
    out = RunReader(run_dir / "r").outcome()
    assert out["outcome"] == "no_answer" and "FINALIZATION_RESERVE" in out["reason"]
    assert main(["run", "--scene", "fake", "--llm", f"mock:{script}", "--max-requests", "0",
                 "--run-dir", str(run_dir / "r0")]) == 2
    capsys.readouterr()
    # the live route prints its plan before the first call; make_llm is replaced by an offline mock here
    import pcharness.agent as agent_pkg
    from pcharness.agent.backends import run_budget
    from pcharness.llm import MockLLM

    seen = {}

    def fake_make_llm(spec, *, max_requests, max_images=12, **kw):
        seen.update(spec=spec, max_requests=max_requests, max_images=max_images)
        return MockLLM([], budget=run_budget(max_requests, max_images), max_attempts=1)
    monkeypatch.setattr(agent_pkg, "make_llm", fake_make_llm)
    assert main(["run", "--scene", "fake", "--task", "t", "--max-requests", "3",
                 "--run-dir", str(run_dir / "nollm")]) == 1   # no live default: --llm is required
    err = capsys.readouterr().err
    assert "no model selected" in err and "openai" in err and "vllm" in err and seen == {}
    assert main(["run", "--scene", "fake", "--task", "t", "--max-requests", "3", "--llm", "openai:some-model",
                 "--run-dir", str(run_dir / "live")]) == 4  # the empty mock is an api_failure: FAILED
    err = capsys.readouterr().err
    assert seen == {"spec": "openai:some-model", "max_requests": 3, "max_images": None}  # no image limit by default
    assert "LIVE model openai:some-model: at most 3 API calls" in err and "no image limit" in err
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO(""))
    assert main(["chat", "--scene", "fake", "--llm", f"mock:{script}", "--run-dir", str(run_dir / "c")]) == 1
    assert main(["run", "--llm", f"mock:{script}"]) == 1  # no scene
    assert "no task given" in capsys.readouterr().err


def test_exit_codes():
    assert exit_code({"outcome": "answer"}) == 0
    assert exit_code({"outcome": "no_answer"}) == 2
    assert exit_code(None) == 2
    assert exit_code({"outcome": "cancelled"}) == 3
    assert exit_code({"outcome": "failed"}) == 4
    assert exit_code({"outcome": "no_answer", "reason": "budget refused"}) == 5
    # a refused session or day budget is exit code 5
    assert exit_code({"outcome": "budget_refused", "reason": "llm session budget exhausted"}) == 5
    assert exit_code({"outcome": "budget_refused", "reason": "llm day budget exhausted"}) == 5
    assert exit_code({"outcome": "no_answer", "reason": "request budget exhausted"}) == 2


# ------------------------------------------------------------------------------------------------ render / scenes
def test_render_one_off(run_dir, capsys):
    out = run_dir / "boxes.png"
    assert main(["render", "--scene", "synthetic:boxes3", "--preset", "oblique", "--out", str(out)]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["foreground_px"] > 1000 and info["camera"]["projection"] == "perspective"
    from PIL import Image

    with Image.open(out) as im:
        assert im.size == (640, 478)
    assert main(["render", "--scene", "fake"]) == 1
    assert not list(run_dir.glob("**/events.jsonl"))  # no run dir


def test_scenes_lists_synthetic(capsys):
    assert main(["scenes", "--dataset", "synthetic"]) == 0
    out = capsys.readouterr().out.split()
    assert "synthetic:table_chairs" in out and "synthetic:boxes3" in out
    assert main(["scenes", "--dataset", "nope"]) == 1


def test_usage_errors_exit_1(capsys):
    assert main(["manual", "--bogus"]) == 1
    assert main(["--help"]) == 0
    assert main(["manual"]) == 1


# ------------------------------------------------------------------------------------------------ registry selection
def test_registry_is_the_real_tool_registry():
    from pcharness.cli import session
    from pcharness.tools import ToolRegistry

    reg = session.tool_registry("T1", False)
    assert isinstance(reg, ToolRegistry)



# ------------------------------------------------------------------------------------------------ interactive approvals
@pytest.mark.parametrize("answer,approved", [("y", True), ("n", False), ("", False)])
def test_terminal_prompt_bound_to_token(run_dir, answer, approved):
    import io

    from pcharness.cli.approvals import TerminalApprovals, approval_policy
    from pcharness.cli.manual import ManualSession
    from pcharness.cli.session import build_engine

    s = build_engine("fake", edit=True, run_dir=run_dir / "run", approval_policy=approval_policy(True, False))
    prompts: list[str] = []
    ap = TerminalApprovals(s.engine, ask=lambda p: (prompts.append(p), answer)[1])
    s.engine.bus.subscribe(ap, lossless=True)
    ms = ManualSession(s.engine, ap, io.StringIO(), err=io.StringIO())
    ms.start()
    for line in ('view.preset {"preset":"top"}', 'select.pick {"render_id":"r:2","pixel":[320,240]}',
                 'select.save {"source":"prev:1","name":"s"}', 'edit.delete {"handle":"sel:1"}'):
        ms.handle(line)
    s.engine.finish("no_answer", "test")
    s.engine.close()
    assert len(prompts) == 1 and "points.delete" in prompts[0] and "apr:" in prompts[0]
    res = [e["payload"] for e in _events(run_dir / "run") if e["type"] == "approval_resolved"]
    assert len(res) == 1 and res[0]["approved"] is approved and res[0]["by"] == "human" and res[0]["accepted"]
    assert ms.last_obs.status == ("ok" if approved else "error")
