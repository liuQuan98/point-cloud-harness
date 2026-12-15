"""Prompt options: ``ego_pose`` (lists ``view.ego`` plus one rule) and ``benchmark`` (one rule; edit off). Every variant
stays within the 4,000-token cap, base prompts list no ``view.ego``, the options only add lines, snapshot
``prompt_T1_bench_ego.md``; plus a given-object mock episode (zero API calls). Regenerate the snapshot with
``PCH_UPDATE_SNAPSHOTS=1``."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from pcharness.agent import Agent, ImageRetention, PromptConfig, ScriptPolicy
from pcharness.agent.backends import run_budget
from pcharness.agent.loop import prompt_options
from pcharness.agent.prompt import (
    BENCHMARK_OPTION,
    EGO_POSE_OPTION,
    TOKEN_TARGET,
    build_system_prompt,
    estimate_tokens,
    listed_tools,
    prompt_actions,
)
from pcharness.llm import MockLLM
from pcharness.runtime.protocol import parse_action, validate_args
from pcharness.tools import ToolRegistry

SNAP = Path(__file__).parent / "golden"
EGO_LINE = "call `view.ego` first (strongly recommended)"
BENCH_LINE = "follows the task's format instruction exactly"
COMBOS = [("T0", False), ("T0", True), ("T1", False), ("T1", True), ("T2", False), ("T2", True)]


def _variants():
    """Every option combination: Mask3D (none / masks / labels; T1+), composite, ego pose, benchmark (edit off)."""
    for track, edit in COMBOS:
        for m3d in [()] if track == "T0" else [(), ("mask3d",), ("mask3d", "mask3d_labels")]:
            for comp in ((), ("composite_first_view",)):
                for ego in ((), (EGO_POSE_OPTION,)):
                    for bench in ((), (BENCHMARK_OPTION,)):
                        if bench and edit:
                            continue
                        yield track, edit, m3d + comp + ego + bench


VARIANTS = list(_variants())


@pytest.mark.parametrize("track, edit, opts", VARIANTS, ids=["-".join((t, "e" if e else "") + o) for t, e, o in VARIANTS])
def test_every_variant_within_cap(track, edit, opts):
    reg = ToolRegistry(track, edit)
    p = build_system_prompt(reg, track, edit, opts)
    n = estimate_tokens(p)
    assert TOKEN_TARGET[0] <= n <= TOKEN_TARGET[1], (track, edit, opts, n)
    assert ("| `view.ego` |" in p) == (EGO_POSE_OPTION in opts)
    assert (EGO_LINE in p) == (EGO_POSE_OPTION in opts)
    assert (BENCH_LINE in p) == (BENCHMARK_OPTION in opts)
    assert ("view.ego" in listed_tools(reg, track, edit, opts)) == (EGO_POSE_OPTION in opts)
    for raw in prompt_actions(p):
        env = parse_action(raw)
        validate_args(reg.specs()[env.tool], env.args)


def test_benchmark_needs_edit_off():
    with pytest.raises(ValueError):
        build_system_prompt(ToolRegistry("T1", True), "T1", True, (BENCHMARK_OPTION,))


@pytest.mark.parametrize("track, edit", COMBOS)
def test_base_prompts_never_list_view_ego(track, edit):
    p = build_system_prompt(ToolRegistry(track, edit), track, edit)
    assert "view.ego" not in p and "Benchmark" not in p


@pytest.mark.parametrize("track", ["T0", "T1"])
def test_options_only_add_lines(track):
    base = build_system_prompt(ToolRegistry(track, False), track, False).splitlines()
    p = build_system_prompt(ToolRegistry(track, False), track, False, (EGO_POSE_OPTION, BENCHMARK_OPTION))
    added = [ln for ln in p.splitlines() if ln not in base]
    rows = [ln for ln in added if ln.startswith("| `view.ego` |")]
    text = [ln for ln in added if not ln.startswith("|")]
    # ego: the rule (2 lines), the frame line naming bare "ego" and (T1) the operand line naming "ego"; benchmark:
    # its rule (3 lines) and rule 8 without the abstain sentence (an absent object is answered in the task's format)
    n_operand = 1 if track == "T1" else 0
    assert len(rows) == 1 and len(text) == 7 + n_operand and all(len(ln) <= 120 for ln in text)
    removed = [ln for ln in base if ln not in p.splitlines()]
    assert len(removed) == 3 + n_operand and any("frame `\"world\"`" in ln for ln in removed)
    assert ('`"ego"` (observer\'s eye)' in p) == (track == "T1")
    assert any("Abstain only if" in ln for ln in removed) and "Abstain" not in p
    assert '`"ego"` (task pose)' in p and "Grounding\n   is scored only on referring tasks" in p
    assert "if an object is absent, say so in the task's answer format (e.g. No, 0)" in p


def test_snapshot():
    name = "prompt_T1_bench_ego.md"
    p = build_system_prompt(ToolRegistry("T1", False), "T1", False,
                            ("composite_first_view", EGO_POSE_OPTION, BENCHMARK_OPTION))
    path = SNAP / name
    if os.environ.get("PCH_UPDATE_SNAPSHOTS") == "1":
        path.write_text(p, encoding="utf-8")
    assert path.read_text(encoding="utf-8") == p, f"prompt changed; review and regenerate {name}"


# ------------------------------------------------------------------------------------------------ engine + agent


def _engine(run_dir, **kw):
    import sys

    from pcharness.render import Renderer
    from pcharness.runtime import AutoDeny, Engine
    from pcharness.scene import SceneStore

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from tl_helpers import scene

    return Engine(SceneStore(scene("boxes3"), seed=0), Renderer(), ToolRegistry("T1", False), run_dir, track="T1",
                  approval_policy=AutoDeny(), run_id="bench", **kw)


def test_prompt_options_from_engine_and_config(run_dir):
    eng = _engine(run_dir / "a", ego_pose={"position": [0, 0, 0], "yaw_deg": 0}, first_view="composite_a")
    assert prompt_options(eng) == ("composite_first_view", EGO_POSE_OPTION)
    agent = Agent(eng, MockLLM(lambda m: None, budget=run_budget(2, 4)), PromptConfig(options=(BENCHMARK_OPTION,)))
    assert agent.prompt_options == ("composite_first_view", EGO_POSE_OPTION, BENCHMARK_OPTION)
    assert EGO_LINE in agent.system_prompt and BENCH_LINE in agent.system_prompt
    eng.close()
    eng = _engine(run_dir / "b")
    assert prompt_options(eng) == ()
    eng.close()


def test_given_object_mock_episode(run_dir):
    """A caption-style episode: obj:1 is the given object (ledger, o:0, composite tint), the agent inspects it and
    answers; nothing in the run records it as ground truth."""
    from pcharness.runtime.task_inputs import GivenSelection

    red = list(range(3000, 4500))      # boxes3 red box (tests/tools/tl_helpers.py)
    eng = _engine(run_dir / "g", first_view="composite_a", given=GivenSelection(red, source="fake proposal 7"))
    script = ['select.show {"handles":["obj:1"]}',
              'answer.final {"answer":"Answer: A small red box.","grounding":[],"confidence":0.6,'
              '"limitations":"caption task; no grounding needed"}']
    pol = ScriptPolicy(script)
    seen = []

    def fn(messages):
        seen.append(messages)
        return pol(messages)
    llm = MockLLM(fn, budget=run_budget(10, 12), max_attempts=1)
    agent = Agent(eng, llm, PromptConfig(options=(BENCHMARK_OPTION,)), ImageRetention(keep_last=3))
    out = agent.run("Describe the object outlined in cyan (obj:1).", 10)
    assert out.outcome == "answer" and out.requests == 2
    rd = Path(eng.run_dir)
    evs = [json.loads(x) for x in (rd / "events.jsonl").read_text().splitlines()]
    obs = [e["payload"] for e in evs if e["type"] == "observation"]
    assert obs[0]["result"]["given"]["handle"] == "obj:1"
    assert obs[0]["ledger"]["handles"]["obj:1"]["name"] == "given: the object to describe"
    assert all(t["given_visible_px"] > 0 for t in obs[0]["result"]["first_view"]["tiles"])
    assert obs[1]["status"] == "ok"
    first_text = json.dumps([str(p) for p in seen[0][1].content])
    assert "obj:1" in first_text
    run = json.loads((rd / "run.json").read_text())
    assert run["config"]["given"]["ground_truth"] is False and "fake proposal 7" == run["config"]["given"]["source"]
    answer = json.loads((rd / "artifacts" / "answer.json").read_text())
    assert answer["grounding"] == [] and answer["answer"] == "Answer: A small red box."
    assert not [p for p in rd.rglob("*") if "gt" in p.name.lower().split(".")[0].split("_")]
    eng.close()
