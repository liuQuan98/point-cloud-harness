"""A minimal front end over the synthetic fixture scenes for the episode-loop tests: items ``syn-<k>`` on boxes3 /
table_chairs, track T1, the default initial views, a mock script directory or an injected client. No datasets, no
network."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from pcharness.eval.bench.episode_loop import (DEFAULT_MAX_WAIT_H, DEFAULT_TOOL_TIMEOUT_S, UNCHECKED, BatchFrontend,
                                               Episode, budget_gate, call_estimate, confirm_gate, episode_loop,
                                               is_live, locked_diff_text, locked_mismatch, pending, retry_note)
from pcharness.eval.bench.expio import data_profile, harness_info, read_experiment, write_experiment

GENERIC = ['candidate.propose {"scale":"coarse"}',
           'select.from_candidates {"render_id":"r:3","marks":[1]}',
           'select.save {"source":"prev:1","name":"target"}',
           'answer.final {"answer":"1","grounding":[{"handle":"sel:1","role":"target"}],"confidence":0.3,'
           '"limitations":"scripted"}']
SCENES = ("boxes3", "table_chairs")
LOCKED = ("llm", "max_requests", "reasoning_effort", "max_completion_tokens", "keep_images", "data_profile")
LOCKED_DEFAULTS: dict[str, Any] = {"data_profile": UNCHECKED, "reasoning_effort": UNCHECKED,
                                   "max_completion_tokens": UNCHECKED, "keep_images": UNCHECKED}


@dataclass(frozen=True)
class Item:
    key: str
    scene: str = "boxes3"
    prompt: str = "Find the red box."


def items(n: int) -> list[Item]:
    return [Item(f"syn-{k}", SCENES[k % len(SCENES)]) for k in range(n)]


@dataclass
class Cfg:
    out_root: Path
    llm: str
    exp: str = "e1"
    max_requests: int = 6
    max_images: int | None = None
    patient: bool = True
    max_wait_h: float = DEFAULT_MAX_WAIT_H
    tool_timeout_s: float = DEFAULT_TOOL_TIMEOUT_S
    reasoning_effort: str = "medium"
    max_completion_tokens: int = 16000
    keep_images: int | None = None
    budget_profile: str | None = None
    retry_failed: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


def cfg(tmp: Path, **kw: Any) -> Cfg:
    """A config whose offline backend is a mock dir with :data:`GENERIC` as ``default.txt``."""
    s = tmp / "mock"
    s.mkdir(parents=True, exist_ok=True)
    (s / "default.txt").write_text("\n".join(GENERIC) + "\n", encoding="utf-8")
    return Cfg(**{"out_root": tmp / "eval", "llm": f"mock:{s}", **kw})


class SynFrontend(BatchFrontend):
    def __init__(self, c: Cfg) -> None:
        self.c = c

    def budget(self, item: Item) -> tuple[int, int | None]:
        return self.c.max_requests, self.c.max_images

    def row_fields(self, item: Item) -> dict[str, Any]:
        return {"task_id": item.key}

    def config(self, item: Item, run_id: str, max_requests: int, max_images: int) -> dict[str, Any]:
        c = self.c
        return {"mode": "eval", "exp": c.exp, "task_id": item.key, "run_key": item.key, "llm": c.llm,
                "live": is_live(c.llm), "max_requests": max_requests, "max_images": max_images,
                "keep_images": c.keep_images, "reasoning_effort": c.reasoning_effort,
                "max_completion_tokens": c.max_completion_tokens}

    def build(self, item: Item, run_dir: Path, run_id: str, config: dict[str, Any]) -> Episode:
        from pcharness.agent.loop import DEFAULT_INITIAL_VIEWS
        from pcharness.render import Renderer
        from pcharness.runtime import AutoDeny, Engine
        from pcharness.scene import SceneStore, fixtures
        from pcharness.tools import ToolRegistry

        eng = Engine(SceneStore(fixtures.make(item.scene), seed=0), Renderer(), ToolRegistry("T1", False), run_dir,
                     track="T1", edit=False, approval_policy=AutoDeny(), run_id=run_id, stale_observation="error",
                     config=config)
        mr, mi = self.budget(item)
        return Episode(eng, item.prompt, mr, mi, DEFAULT_INITIAL_VIEWS)

    def offline_llm(self, item: Item, max_requests: int, max_images: int) -> Any:
        from pcharness.agent.backends import make_llm

        kind, _, arg = self.c.llm.partition(":")
        spec = f"mock:{Path(arg) / 'default.txt'}" if kind == "mock" and Path(arg).is_dir() else self.c.llm
        return make_llm(spec, max_requests=max_requests, max_images=max_images)


def run_batch(c: Cfg, todo_items: list[Item], *, confirm_calls: int | None = None, log: Callable[[str], None] = print,
              llm_factory: Callable[..., Any] | None = None) -> int:
    """Plan, gate and run ``todo_items`` through :func:`episode_loop` (a small front end like the benchmark
    runner's)."""
    exp_dir = Path(c.out_root) / c.exp
    want = {"llm": c.llm, "max_requests": c.max_requests, "reasoning_effort": c.reasoning_effort,
            "max_completion_tokens": c.max_completion_tokens, "keep_images": c.keep_images,
            "data_profile": data_profile(), "harness": harness_info(), "live": is_live(c.llm)}
    old = read_experiment(exp_dir)
    diff = locked_mismatch(old, want, LOCKED, LOCKED_DEFAULTS)
    if diff:
        log(f"{exp_dir}: experiment.json differs in {diff} ({locked_diff_text(old, want, diff, LOCKED_DEFAULTS)})")
        return 1
    fe = SynFrontend(c)
    todo = pending(todo_items, exp_dir, c.retry_failed)
    est = call_estimate(todo, fe.budget)
    log(f"experiment {c.exp}: {len(todo_items)} items planned, {len(todo_items) - len(todo)} already finished, "
        f"{len(todo)} to run; call estimate {est}")
    if is_live(c.llm):
        log(retry_note(est, c.patient))
    code = budget_gate(c.exp, c.llm, c.budget_profile, est, log, approved_calls=confirm_calls)
    if code is not None:
        return code
    code = confirm_gate(c.llm, confirm_calls, est, log)
    if code is not None:
        return code
    if not todo:
        return 0
    exp_dir.mkdir(parents=True, exist_ok=True)
    write_experiment(exp_dir, {**old, **want} if old else {**want, "created": time.strftime("%Y-%m-%dT%H:%M:%S")})
    return episode_loop(c.exp, exp_dir, todo, fe, llm=c.llm, budget_profile=c.budget_profile,
                        approved_calls=confirm_calls, reasoning_effort=c.reasoning_effort,
                        max_completion_tokens=c.max_completion_tokens, keep_images=c.keep_images, log=log,
                        llm_factory=llm_factory, tool_timeout_s=c.tool_timeout_s or None, patient=c.patient,
                        max_wait_h=c.max_wait_h)


def run_json(exp_dir: Path, key: str) -> dict[str, Any]:
    return json.loads((exp_dir / key / "run.json").read_text(encoding="utf-8"))
