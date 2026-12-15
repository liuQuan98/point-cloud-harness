"""Helpers for the agent tests: fake engines, scripted mock LLMs, event access. No network, no LLMClient."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pcharness.agent import Agent, ImageRetention, PromptConfig, ScriptPolicy
from pcharness.agent.backends import run_budget
from pcharness.llm import MockLLM, MockReply
from pcharness.runtime.fakes import make_fake_engine

PICK = 'select.pick {"render_id":"r:3","pixel":[320,240]}'
SAVE = 'select.save {"source":"prev:1","name":"s"}'
FINAL = ('answer.final {"answer":"x","grounding":[{"handle":"sel:1","role":"target"}],"confidence":0.5,'
         '"limitations":"mock"}')
TOP = 'view.preset {"preset":"top"}'


def fake_agent(run_dir: Path, script: list[Any] | Any, *, track: str = "T1", edit: bool = False,
               approval: str = "deny", cfg: PromptConfig | None = None, keep_last: int | None = None,
               max_requests: int = 10, max_images: int | None = None, **engine_kw: Any) -> tuple[Agent, MockLLM]:
    """An Agent over the fake engine and a MockLLM. ``script`` items are ScriptPolicy lines (str) or
    ``MockReply`` (a reply whose ``text`` may be a ScriptPolicy line), or a callable script."""
    eng = make_fake_engine(run_dir, track=track, edit=edit, approval=approval, **engine_kw)
    if callable(script):
        fn = script
    else:
        pol = ScriptPolicy([])
        items = list(script)

        def fn(messages):
            if not items:
                return None
            it = items.pop(0)
            if isinstance(it, MockReply):
                return MockReply(**{**it.__dict__, "text": pol.reply(it.text, messages) if it.text else it.text})
            return pol.reply(it, messages)
    llm = MockLLM(fn, budget=run_budget(max_requests, max_images), max_attempts=1)
    return Agent(eng, llm, cfg or PromptConfig(), ImageRetention(keep_last=keep_last)), llm


def events(run_dir: Path) -> list[dict[str, Any]]:
    """All events of a run dir, in order."""
    return [json.loads(x) for x in (Path(run_dir) / "events.jsonl").read_text().splitlines() if x.strip()]


def observations(run_dir: Path) -> list[dict[str, Any]]:
    """Observation payloads, in order."""
    return [e["payload"] for e in events(run_dir) if e["type"] == "observation"]


def of_type(run_dir: Path, t: str) -> list[dict[str, Any]]:
    """Events of one type."""
    return [e for e in events(run_dir) if e["type"] == t]
