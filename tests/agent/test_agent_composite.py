"""Composite first view through the agent (mock LLM only, zero API calls): the prompt flag and token caps, one
image for o:0, mock episodes for both layouts that pick on a tile (synthetic room via ``pch run``; the real dev room
via the eval runner when its manifest and dataset are readable), GUI view model and replay support, no GT leak."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from ag_helpers import observations

from pcharness.agent import Agent, ImageRetention, PromptConfig, ScriptPolicy
from pcharness.agent.backends import run_budget
from pcharness.agent.loop import COMPOSITE_OPTION, prompt_options
from pcharness.agent.prompt import TOKEN_TARGET, build_system_prompt, estimate_tokens
from pcharness.cli.main import main
from pcharness.cli.session import build_engine
from pcharness.llm import ImagePart, MockLLM, TextPart
from pcharness.tools import ToolRegistry

SNAP = Path(__file__).parent / "golden"
LINE = "`o:0` may be one 2x2 overview"
ROOM = "synthetic:table_chairs"


@pytest.fixture(autouse=True)
def _no_live_llm(monkeypatch):
    import pcharness.llm.client as client

    def boom(*a, **k):
        raise AssertionError("LLMClient must not be constructed in mock episodes")
    monkeypatch.setattr(client.LLMClient, "__init__", boom)


def _mask3d(cond):
    from pcharness.segment.mask3d import from_arrays
    from pcharness.segment.mask3d_proposals import Mask3DSource
    from pcharness.testing.mask3d import fake_mask_arrays

    arrays = fake_mask_arrays([[0, 1, 2]], [0.9], [0], label_names=["thing"], fingerprint="f" * 64, n_points=10)
    return Mask3DSource("masks" if cond == "m3d" else "labels", from_arrays(arrays))


# ------------------------------------------------------------------------------------------------ prompt
@pytest.mark.parametrize("track, edit", [("T0", False), ("T0", True), ("T1", False), ("T1", True), ("T2", False),
                                         ("T2", True)])
@pytest.mark.parametrize("cond", [None, "m3d", "m3d_labels"])
def test_every_variant_within_cap(track, edit, cond):
    if track == "T0" and cond:
        pytest.skip("T0 has no Mask3D")
    reg = ToolRegistry(track, edit, mask3d=None if cond is None else _mask3d(cond))
    for comp in (False, True):
        opts = tuple(reg.prompt_options) + ((COMPOSITE_OPTION,) if comp else ())
        p = build_system_prompt(reg, track, edit, opts)
        n = estimate_tokens(p)
        assert TOKEN_TARGET[0] <= n <= TOKEN_TARGET[1], (track, edit, cond, comp, n)
        assert (LINE in p) == comp


def test_composite_line_is_the_only_addition():
    for track, edit in (("T0", False), ("T1", True)):
        reg = ToolRegistry(track, edit)
        base = build_system_prompt(reg, track, edit)
        p = build_system_prompt(reg, track, edit, (COMPOSITE_OPTION,))
        added = [ln for ln in p.splitlines() if ln not in base.splitlines()]
        assert len(added) == 1 and LINE in added[0] and len(added[0]) <= 120
        assert p.replace(added[0] + "\n", "") == base


def test_snapshot():
    p = build_system_prompt(ToolRegistry("T1", False), "T1", False, (COMPOSITE_OPTION,))
    path = SNAP / "prompt_T1_composite.md"
    if os.environ.get("PCH_UPDATE_SNAPSHOTS") == "1":
        path.write_text(p, encoding="utf-8")
    assert path.read_text(encoding="utf-8") == p, "prompt changed; review and regenerate prompt_T1_composite.md"


def test_prompt_options_from_engine(run_dir):
    eng = build_engine(ROOM, run_dir=run_dir / "c", first_view="composite_b").engine
    assert prompt_options(eng) == (COMPOSITE_OPTION,)
    agent = Agent(eng, MockLLM(lambda m: None, budget=run_budget(2, 4)), PromptConfig())
    assert LINE in agent.system_prompt
    eng.close()
    eng = build_engine(ROOM, run_dir=run_dir / "d", first_view="default").engine
    assert prompt_options(eng) == ()
    assert LINE not in Agent(eng, MockLLM(lambda m: None, budget=run_budget(2, 4)), PromptConfig()).system_prompt
    eng.close()


# ------------------------------------------------------------------------------------------------ delivery
def _agent(run_dir, layout, script, max_requests=4):
    eng = build_engine(ROOM, run_dir=run_dir / layout, first_view=layout, stale_observation="error").engine
    pol = ScriptPolicy(list(script))
    seen = []

    def fn(messages):
        seen.append(messages)
        return pol(messages)
    llm = MockLLM(fn, budget=run_budget(max_requests, 12), max_attempts=1)
    return Agent(eng, llm, PromptConfig(), ImageRetention(keep_last=3)), seen


@pytest.mark.parametrize("layout", ["composite_a", "composite_b"])
def test_o0_is_one_image_and_tiles_are_named(run_dir, layout):
    final = ('answer.final {"answer":"-","grounding":[],"confidence":0,"limitations":"dry","abstain":true}')
    agent, seen = _agent(run_dir, layout, [final])
    out = agent.run("Find the table.", 4)
    assert out.outcome == "answer" and out.images == 1
    first = seen[0][1]                       # the first user message: task, o:0 text, one image
    parts = first.content
    imgs = [p for p in parts if isinstance(p, ImagePart)]
    assert len(imgs) == 1
    tags = [p.text for p in parts if isinstance(p, TextPart) and p.text.startswith("[image")]
    obs0 = observations(agent.engine.run_dir)[0]
    order = {"composite_a": "r:4,r:3,r:1,r:2", "composite_b": "r:1,r:2,r:3,r:4"}[layout]   # tiles in slot order
    assert tags == [f"[image 1: composite overview, no render_id; tiles {order}, tile-local pixels]"]
    assert obs0["images"] == [] and obs0["result"]["first_view"]["layout"] == layout
    # no initial view beyond o:0; the composite replaced them
    assert [o["observation_id"] for o in observations(agent.engine.run_dir)] == ["o:0", "o:1"]
    text = json.dumps(obs0["result"]).lower()
    assert "chair" not in text and "table" not in text      # no class names (GT) in what the agent sees


def test_evicted_composite_caption(run_dir):
    from pcharness.agent.context import Conversation

    agent, _ = _agent(run_dir, "composite_b", [])
    agent.start("t", 4)
    conv = Conversation(agent.system_prompt, ImageRetention(keep_last=0))
    conv.turns = agent.conv.turns
    texts = [p.text for m in conv.messages()[1:] for p in m.content if isinstance(p, TextPart)]
    assert any(t.startswith("[image composite evicted: 2x2 first view (composite_b); its tiles r:1,r:2,r:3,r:4")
               for t in texts)
    agent.cancel()
    agent.engine.close()


# ------------------------------------------------------------------------------------------------ mock episodes
PICK = 'select.pick {"render_id":"r:2","pixel":[320,239],"radius_px":8}'
SAVE_FINAL = ('answer.final {"answer":"Picked a point on the table.","grounding":[{"handle":"prev:1",'
              '"role":"target"}],"confidence":0.3,"limitations":"one picked point"}')


@pytest.mark.parametrize("layout", ["composite_a", "composite_b"])
def test_mock_episode_synthetic_picks_on_a_tile(run_dir, layout):
    script = run_dir / "script.txt"
    script.write_text("\n".join([PICK, SAVE_FINAL]) + "\n", encoding="utf-8")
    run = run_dir / "run"
    code = main(["run", "--scene", ROOM, "--track", "T1", "--task", "Find the table.", "--llm", f"mock:{script}",
                 "--run-dir", str(run), "--no-sheet", "--max-requests", "4", "--first-view", layout])
    assert code == 0
    obs = observations(run)
    pick = next(o for o in obs if o.get("action_id") == "a:1")
    assert pick["status"] == "ok" and pick["created"] == ["prev:1"], pick.get("error")
    tile = next(t for t in obs[0]["result"]["first_view"]["tiles"] if t["render_id"] == "r:2")
    assert tile["plan"] is False and tile["view"] == (2 if layout == "composite_a" else 1)
    answer = json.loads((run / "artifacts" / "answer.json").read_text())
    assert answer["grounding"][0]["n_active"] == 1
    man = json.loads((run / "run.json").read_text())
    assert man["config"]["first_view"] == layout and man["outcome"]["outcome"] == "answer"


@pytest.mark.needs_eval
def test_benchmark_runner_locks_first_view():
    from pcharness.eval.bench.run import LOCKED

    assert "first_view" in LOCKED


# ------------------------------------------------------------------------------------------------ GUI / replay
def test_gui_model_and_replay_show_the_composite(run_dir):
    from pcharness.cli.replay import write_contact_sheet, write_html
    from pcharness.gui.viewmodel import WorkspaceModel
    from pcharness.runtime import RunReader

    final = ('answer.final {"answer":"-","grounding":[],"confidence":0,"limitations":"dry","abstain":true}')
    agent, _ = _agent(run_dir, "composite_a", [final])
    agent.run("t", 4)
    agent.engine.close()
    rd = agent.engine.run_dir
    evs = [json.loads(x) for x in (rd / "events.jsonl").read_text().splitlines()]
    m = WorkspaceModel(rd).apply_all(evs)
    card = m.cards["o:0"]
    assert len(card.images) == 1 and card.images[0].variant == "composite"
    assert card.images[0].render_id == "r:1"                      # View 1 (camera SW) in layout A
    assert m.image_path(card.images[0].render_id, "composite") == rd / "artifacts" / "first_view_o0.png"
    assert m.latest_render() == "r:1" and m.first_view["tiles"] == ["r:4", "r:3", "r:1", "r:2"]
    for rid in ("r:1", "r:2", "r:3", "r:4"):                      # tiles are ordinary renders
        assert m.image_path(rid, "clean").exists()
    reader = RunReader(rd)
    ims = list(reader.images())
    assert ims[0].render_id == "composite" and ims[0].path.name == "first_view_o0.png"
    page = write_html(reader, run_dir / "replay.html").read_text()
    assert "first_view_o0.png" in page and "composite first view (no render_id)" in page
    assert write_contact_sheet(reader, run_dir / "sheet.png") is not None
