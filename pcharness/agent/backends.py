"""LLM backends for an episode, and agent-safe task files.

``make_llm(spec, max_requests=..., max_images=...)``:

- ``ROUTE`` or ``ROUTE:MODEL`` (a route in ``configs/llm.yaml``, e.g. ``openai:<model>``, ``vllm:<model>``): the
  live client, **only** via ``LLMClient.from_config(spec, budget=...)`` (persistent ledger
  ``outputs/llm_ledger.jsonl``, retries charged). The API key is resolved by :mod:`pcharness.llm` at call time;
  nothing here touches it. There is no default route.
- ``mock:FILE``: :class:`pcharness.llm.MockLLM` over :class:`ScriptPolicy` (one reply per line, see there).
- ``replay:RUN_DIR``: :class:`pcharness.llm.ScriptedReplayLLM` replaying the ``llm_response`` events of a run.

``load_task(path, task_id)`` reads one **agent-safe** task (a ``tasks.jsonl`` of
``AgentTask`` lines) without importing ``pcharness.eval``: the closed key set is
checked here, so a private answers file is rejected.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pcharness.llm import Budget, Message, MockLLM, ScriptedReplayLLM

#: Keys of an agent-safe task line.
AGENT_TASK_KEYS = frozenset({"task_id", "scene_ref", "prompt", "track", "edit", "initial_views", "budget"})

_SHORTHAND = re.compile(r"^([a-z_]+\.[a-z_]+)\s*(\{.*\})?\s*$")
_OBS_ID = re.compile(r'"observation_id":"(o:\d+)"')
_ACTION_N = re.compile(r'"action_id"\s*:\s*"a:(\d+)"')


def latest_observation_id(messages: list[Message]) -> str:
    """The last ``observation_id`` in the last user message (``o:0`` if none)."""
    for m in reversed(messages):
        if m.role == "user":
            ids = _OBS_ID.findall(m.text())
            if ids:
                return ids[-1]
    return "o:0"


class ScriptPolicy:
    """A scripted "model" for :class:`MockLLM` (callable ``fn(messages) -> str | None``).

    Each non-empty line is one reply:

    - ``TOOL {ARGS}`` (e.g. ``view.preset {"preset":"top"}``): completed into an envelope with a fresh ``a:n``
      (above every ``a:n`` in earlier replies) and the latest ``observation_id`` found in the request, so scripts
      survive renumbering;
    - several ``TOOL {ARGS}`` joined by `` ;; ``: one batch reply, each completed as
      above with consecutive ``a:n``, one envelope per line;
    - a JSON string ``"..."``: its decoded text verbatim (fenced or multi-line replies);
    - anything else, including ``{...}`` envelopes and prose: verbatim;
    - ``#`` comments and ``:`` meta lines (``:approve`` from manual scripts) are skipped.

    Returns None when the script is exhausted (MockLLM reports a fatal ``api_failure``).
    """

    def __init__(self, lines: list[str]) -> None:
        self.lines = [s for s in (x.strip() for x in lines) if s and not s.startswith("#") and not s.startswith(":")]
        self.i = 0
        self.n = 0

    @classmethod
    def from_file(cls, path: str | Path) -> "ScriptPolicy":
        """Read a script file (UTF-8)."""
        return cls(Path(path).read_text(encoding="utf-8").splitlines())

    def reply(self, line: str, messages: list[Message]) -> str:
        """The reply text for one script line given the request."""
        if line.startswith('"'):
            try:
                v = json.loads(line)
                if isinstance(v, str):
                    return v
            except ValueError:
                pass
            return line
        parts = [p.strip() for p in line.split(" ;; ")] if not line.startswith("{") else []
        if len(parts) > 1 and all(_SHORTHAND.match(p) for p in parts):
            return "\n".join(self._complete(p, messages) for p in parts)
        if _SHORTHAND.match(line) and not line.startswith("{"):
            return self._complete(line, messages)
        return line

    def _complete(self, line: str, messages: list[Message]) -> str:
        """One ``TOOL {ARGS}`` shorthand as a complete envelope (the text verbatim if its args are not JSON)."""
        m = _SHORTHAND.match(line)
        assert m is not None
        try:
            args = json.loads(m.group(2)) if m.group(2) else {}
        except ValueError:
            return line
        used = [int(n) for msg in messages if msg.role == "assistant" for n in _ACTION_N.findall(msg.text())]
        self.n = max([self.n, *used]) + 1
        return json.dumps({"protocol": "pch/1", "action_id": f"a:{self.n}",
                           "observation_id": latest_observation_id(messages), "tool": m.group(1), "args": args},
                          separators=(",", ":"))

    def __call__(self, messages: list[Message]) -> str | None:
        if self.i >= len(self.lines):
            return None
        line = self.lines[self.i]
        self.i += 1
        return self.reply(line, messages)


def run_budget(max_requests: int, max_images: int | None = None, budget_cfg: dict[str, Any] | None = None,
               experiment_calls: int | None = None) -> Budget:
    """A :class:`Budget` with the run limits set (session/day limits from ``budget_cfg``). With
    ``experiment_calls`` (an experiment the user approved at N calls) the session limit is N, there is no day limit,
    and the calls are charged in the ``experiment`` scope, outside the chat day limit."""
    if experiment_calls is not None:
        from pcharness.llm.budget import EXPERIMENT_SCOPE, NO_DAY_LIMIT

        return Budget(max_requests_per_run=int(max_requests), max_images_per_run=_imgs(max_images),
                      max_requests_per_session=int(experiment_calls), max_requests_per_day=NO_DAY_LIMIT,
                      max_concurrency=int((budget_cfg or {}).get("max_concurrency", 1)), scope=EXPERIMENT_SCOPE)
    return Budget.from_config(budget_cfg, max_requests_per_run=int(max_requests), max_images_per_run=_imgs(max_images))


def _imgs(n: int | None) -> int | None:
    """A per-run image cap, or None for none."""
    return None if n is None else int(n)


def is_live(spec: str | None) -> bool:
    """True for a live route spec (anything that is not ``mock:``/``replay:``; None is not live)."""
    from pcharness.llm import is_live_spec

    return spec is not None and is_live_spec(spec)


def apply_budget_profile(bcfg: dict[str, Any] | None, profile: str, exp: str | None) -> dict[str, Any]:
    """``bcfg`` (the ``budget`` section of ``configs/llm.yaml``) with the named profile's session/day limits applied.
    A profile is scoped to experiments whose name starts with its ``exp_prefix``; anything else raises ValueError.
    Only the eval runner passes a profile."""
    profiles = (bcfg or {}).get("profiles") or {}
    if profile not in profiles:
        raise ValueError(f"unknown budget profile {profile!r} (configs/llm.yaml budget.profiles: {sorted(profiles)})")
    prof = profiles[profile]
    prefix = str(prof.get("exp_prefix") or "")
    if not prefix or not exp or not exp.startswith(prefix):
        raise ValueError(f"budget profile {profile!r} is only for experiments named {prefix}*; got {exp!r}")
    out = {k: v for k, v in (bcfg or {}).items() if k != "profiles"}
    for k in ("max_calls_per_session", "max_calls_per_day"):
        if k in prof:
            out[k] = int(prof[k])
    return out


def make_llm(spec: str | None, *, max_requests: int, max_images: int | None = None,
             budget_profile: str | None = None, profile_exp: str | None = None, experiment_calls: int | None = None,
             **kw: Any) -> Any:
    """The LLM for ``spec`` (module docstring). Offline backends use an in-memory ledger and one attempt per
    request. Raises ValueError (:class:`pcharness.llm.RouteError`) for a missing or malformed spec, an unknown route
    or a route that cannot be resolved (no model, unset base-URL variable); the message lists the routes for a
    missing spec. A missing API key is not checked here: it fails the first request (uncharged). ``budget_profile``
    (live routes only, eval runner only) raises the session/day limits for the experiment ``profile_exp``; see
    :func:`apply_budget_profile`. ``experiment_calls`` (live routes, eval runner only: the user-approved
    ``--confirm-calls N``) replaces the session/day limits with the experiment cap N; see :func:`run_budget`."""
    from pcharness.llm import parse_llm_spec

    s = parse_llm_spec(spec)
    if s.kind == "mock":
        return MockLLM(ScriptPolicy.from_file(s.arg), budget=run_budget(max_requests, max_images), max_attempts=1,
                       **kw)
    if s.kind == "replay":
        return ScriptedReplayLLM(s.arg, budget=run_budget(max_requests, max_images), max_attempts=1, **kw)
    from pcharness.llm import LLMClient, load_route

    _, bcfg = load_route(spec)
    if budget_profile is not None and experiment_calls is None:
        bcfg = apply_budget_profile(bcfg, budget_profile, profile_exp)
    return LLMClient.from_config(spec, budget=run_budget(max_requests, max_images, bcfg, experiment_calls), **kw)


@dataclass(frozen=True)
class TaskSpec:
    """What the agent side uses from an agent-safe task: the prompt and the run settings."""

    task_id: str
    scene: str                     # "<adapter>:<scene_id>"
    voxel_m: float | None
    prompt: str
    track: str
    edit: bool
    initial_views: tuple[dict[str, Any], ...]
    max_requests: int
    max_images: int


def task_from_dict(d: dict[str, Any]) -> TaskSpec:
    """Validate one agent-safe task dict (closed key set) and convert it."""
    if set(d) != AGENT_TASK_KEYS:
        raise ValueError(f"not an agent-safe task (keys {sorted(d)}); expected {sorted(AGENT_TASK_KEYS)}")
    ref = d["scene_ref"]
    opts = ref.get("load_opts") or {}
    return TaskSpec(task_id=d["task_id"], scene=f"{ref['adapter']}:{ref['scene_id']}", voxel_m=opts.get("voxel_m"),
                    prompt=d["prompt"], track=d["track"], edit=bool(d["edit"]),
                    initial_views=tuple(dict(v) for v in d["initial_views"]),
                    max_requests=int(d["budget"]["max_requests"]), max_images=int(d["budget"]["max_images"]))


def load_task(path: str | Path, task_id: str) -> TaskSpec:
    """The task ``task_id`` from an agent-safe ``tasks.jsonl``. Raises KeyError if absent."""
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            if d.get("task_id") == task_id:
                return task_from_dict(d)
    raise KeyError(f"task {task_id!r} not in {path}")


__all__ = ["AGENT_TASK_KEYS", "ScriptPolicy", "TaskSpec", "is_live", "latest_observation_id", "load_task",
           "make_llm", "run_budget", "task_from_dict"]
