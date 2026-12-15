"""Mock episodes on the real stack (SceneStore + Renderer + ToolRegistry): synthetic fixtures (T0 and T1) and
S3DIS office_19 (the calibration scene, T1 no edit; skipped when the dataset is absent). MockLLM only."""

from __future__ import annotations

import json

import numpy as np
import pytest
from ag_helpers import events, observations

from pcharness.agent import Agent, ImageRetention, PromptConfig, ScriptPolicy
from pcharness.agent.backends import run_budget
from pcharness.llm import ImagePart, MockLLM
from pcharness.render import Renderer
from pcharness.runtime import Engine
from pcharness.scene import SceneStore, fixtures
from pcharness.tools import ToolRegistry


class _Clock:
    def __init__(self) -> None:
        self.n = 0

    def __call__(self) -> float:
        self.n += 1
        return self.n / 1000.0


def _agent(run_dir, loaded, lines, track="T1", edit=False, max_requests=10):
    eng = Engine(SceneStore(loaded, seed=0), Renderer(), ToolRegistry.default(track, edit), run_dir, track=track,
                 edit=edit, run_id="agent-real", clock=_Clock())
    llm = MockLLM(ScriptPolicy(lines), budget=run_budget(max_requests, 12), max_attempts=1)
    return Agent(eng, llm, PromptConfig(), ImageRetention(keep_last=3)), llm


def test_t1_episode_on_table_chairs(run_dir):
    lines = ['candidate.propose {"scale":"coarse"}',
             'candidate.inspect {"handles":["ps:1/c:1"]}',
             'select.save {"source":"ps:1/c:1","name":"candidate 1","label":"furniture","confidence":0.4}',
             'measure.box {"handle":"obj:1"}',
             'answer.final {"answer":"candidate 1","grounding":[{"handle":"obj:1","role":"target"}],'
             '"confidence":0.4,"limitations":"scripted"}']
    agent, llm = _agent(run_dir, fixtures.make("table_chairs"), lines)
    out = agent.run("Ground one piece of furniture.", max_requests=8)
    assert (out.state, out.outcome) == ("FINISHED", "answer") and out.protocol_errors == []
    assert out.images >= 3  # top, oblique, marked (distinct real renders)
    obs = observations(run_dir)
    assert obs[2]["images"][0]["variant"] == "marked" and obs[2]["images"][0]["marks"]
    ans = json.loads((run_dir / "artifacts" / "answer.json").read_text())
    assert ans["grounding"][0]["n_active"] > 0
    # every request carries the images of at most 3 observations, each sent unresized as PNG
    for req in llm.requests:
        imgs = [p for m in req for p in m.images()]
        assert len(imgs) <= 6 and all(isinstance(p, ImagePart) and p.data[:4] == b"\x89PNG" for p in imgs)


def test_t0_episode_on_boxes3(run_dir):
    lines = ['select.pick {"render_id":"r:1","pixel":[320,239],"radius_px":8}',
             'select.save {"source":"prev:1","name":"seed","label":"box","confidence":0.3}',
             'select.show {"handles":["obj:1"]}',
             'answer.final {"answer":"a box","grounding":[{"handle":"obj:1","role":"target"}],"confidence":0.3,'
             '"limitations":"one picked point"}']
    agent, llm = _agent(run_dir, fixtures.make("boxes3"), lines, track="T0")
    assert "candidate.propose" not in agent.system_prompt
    out = agent.run("Point at a box.", max_requests=6)
    errs = [e["code"] for e in out.protocol_errors]
    assert out.outcome == "answer", errs
