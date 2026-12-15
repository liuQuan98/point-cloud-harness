"""Engine construction for the CLI: scene ids, run directories, tool registry selection.

Scene ids are ``<adapter>:<scene>`` (``s3dis:Area_5/office_19``, ``synthetic:table_chairs``), resolved through
:func:`pcharness.data.load_scene` (registry; dataset paths only via ``roots()``). The special id ``fake``
builds the fakes (``FakeStore``/``FakeRenderer``/``FakeRegistry``) and needs no data or renderer.

Run directories default to ``outputs/runs/<run_id>/`` under the repository root.
"""

from __future__ import annotations

import json
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = REPO_ROOT / "outputs" / "runs"
FAKE_SCENE = "fake"


def new_run_id(prefix: str) -> str:
    """``<prefix>-YYYYmmdd-HHMMSS-xxxx`` (local time, 4 random hex digits)."""
    return f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"


def split_scene_id(scene: str) -> tuple[str, str]:
    """``"s3dis:Area_5/office_19"`` -> ``("s3dis", "Area_5/office_19")``. Raises ValueError without a colon."""
    adapter, sep, sid = scene.partition(":")
    if not sep or not adapter or not sid:
        raise ValueError(f"scene id must be '<adapter>:<scene>' (e.g. s3dis:Area_5/office_19) or "
                         f"'{FAKE_SCENE}', got {scene!r}")
    return adapter, sid


def load_store(scene: str, voxel_m: float | None = None) -> Any:
    """Load ``scene`` into a :class:`pcharness.scene.SceneStore` (seed 0). ``voxel_m`` (metres) is passed to the
    adapter only when given (adapters keep their own default, 0.02 m for S3DIS)."""
    from pcharness.data import load_scene
    from pcharness.scene import SceneStore

    adapter, sid = split_scene_id(scene)
    opts: dict[str, Any] = {}
    if voxel_m is not None:
        opts["voxel_m"] = voxel_m
    return SceneStore(load_scene(adapter, sid, **opts), seed=0)


def tool_registry(track: str, edit: bool, *, notice: Callable[[str], None] | None = None) -> Any:
    """The registry ``ToolRegistry.default(track, edit)``. (``notice`` is kept for call compatibility.)"""
    from pcharness.tools import ToolRegistry

    return ToolRegistry.default(track, edit)


@dataclass
class Session:
    """An engine plus what the CLI needs to describe it."""

    engine: Any
    scene: str
    run_dir: Path
    registry_kind: str  # "tools" | "fake"


def build_engine(scene: str, *, track: str = "T1", edit: bool = False, run_dir: str | Path | None = None,
                 run_prefix: str = "manual", approval_policy: Any = None, voxel_m: float | None = None,
                 stale_observation: str = "warn", repeated_failure_ends_run: bool = True,
                 config: dict[str, Any] | None = None, notice: Callable[[str], None] | None = None,
                 first_view: str | None = None, max_batch: int = 1) -> Session:
    """Build an :class:`pcharness.runtime.Engine` for ``scene``. ``first_view``: the engine option of the same
    name; None = the front-end default ``composite_a``
    (``pch run``/``chat``/``gui`` resolve ``--first-view`` with :func:`resolve_first_view`, which
    keeps a replayed run's own first view). ``max_batch``: actions per reply (default 1, as
    ``pch manual``; agent front ends pass :func:`resolve_max_batch`).

    ``scene == "fake"``: FakeStore/FakeRenderer/FakeRegistry with a deterministic clock (CI smoke runs). Otherwise
    a real ``SceneStore`` and ``Renderer`` (CPU z-buffer backend) and :func:`tool_registry`. The run directory
    (created by the engine) defaults to ``outputs/runs/<run_id>``; ``run_id`` is the directory name.
    """
    if scene == "fake":   # the fake registry has no renderer for composites
        first_view = "default"
    else:                 # front ends default to composite_a
        first_view = resolve_first_view(first_view)
    from pcharness.runtime import Engine

    run_id = Path(run_dir).name if run_dir is not None else new_run_id(run_prefix)
    rd = Path(run_dir) if run_dir is not None else RUNS_DIR / run_id
    if (rd / "events.jsonl").exists():
        raise ValueError(f"{rd} already holds a run (events.jsonl exists); pass a new --run-dir")
    cfg = {"front_end": "pch", "scene": scene, **(config or {})}
    if scene == FAKE_SCENE:
        from pcharness.runtime.fakes import FakeRegistry, _CounterClock
        from pcharness.testing.fakes import FakeRenderer, FakeScene, FakeStore

        eng = Engine(FakeStore(FakeScene(seed=0)), FakeRenderer(), FakeRegistry(), rd, track=track, edit=edit,
                     approval_policy=approval_policy, run_id=run_id, clock=_CounterClock(),
                     stale_observation=stale_observation, repeated_failure_ends_run=repeated_failure_ends_run,
                     config=cfg, first_view=first_view, max_batch=max_batch)
        return Session(eng, scene, rd, "fake")
    from pcharness.render import Renderer

    store = load_store(scene, voxel_m)
    registry = tool_registry(track, edit, notice=notice)
    kind = "tools"
    eng = Engine(store, Renderer(), registry, rd, track=track, edit=edit, approval_policy=approval_policy,
                 run_id=run_id, stale_observation=stale_observation,
                 repeated_failure_ends_run=repeated_failure_ends_run, config=cfg, first_view=first_view,
                 max_batch=max_batch)
    return Session(eng, scene, rd, kind)


def resolve_max_batch(value: int | None, llm: str | None = None) -> int:
    """The ``max_batch`` of an agent run: ``value`` (``--max-batch``) if given, else for
    ``replay:RUN_DIR`` the recorded run's ``run.json`` config value (1 for runs made before batches, so old traces
    replay unchanged), else :data:`pcharness.runtime.batch.FRONT_END_MAX_BATCH`. Raises ValueError for a value out
    of range."""
    from pcharness.runtime.batch import FRONT_END_MAX_BATCH, check_max_batch

    if value is not None:
        return check_max_batch(value)
    if llm and llm.startswith("replay:"):
        man = Path(llm[len("replay:"):]) / "run.json"
        try:
            rec = json.loads(man.read_text(encoding="utf-8")).get("config") or {}
        except (OSError, ValueError):
            rec = {}
        return check_max_batch(int(rec.get("max_batch", 1)))
    return FRONT_END_MAX_BATCH


def recorded_config(llm: str | None) -> dict[str, Any]:
    """``run.json`` ``config`` of the run named by ``--llm replay:RUN_DIR`` ({} for other backends or an unreadable
    file)."""
    if not (llm and llm.startswith("replay:")):
        return {}
    try:
        return json.loads((Path(llm[len("replay:"):]) / "run.json").read_text(encoding="utf-8")).get("config") or {}
    except (OSError, ValueError):
        return {}


def resolve_first_view(value: str | None, llm: str | None = None) -> str:
    """The first view of a ``pch run``/``chat``/``gui`` agent run: ``value``
    (``--first-view``) if given; for ``replay:RUN_DIR`` the recorded run's ``config.first_view`` (``"default"`` for
    runs made before the option existed, so old traces replay unchanged); else
    :data:`pcharness.runtime.first_view.FRONT_END_FIRST_VIEW` (``composite_a``). The engine constructor's own
    default stays ``"default"``."""
    from pcharness.runtime.first_view import FIRST_VIEWS, FRONT_END_FIRST_VIEW

    if value is None:
        value = (str(recorded_config(llm).get("first_view") or "default") if llm and llm.startswith("replay:")
                 else FRONT_END_FIRST_VIEW)
    if value not in FIRST_VIEWS:
        raise ValueError(f"first view must be one of {FIRST_VIEWS}, got {value!r}")
    return value


def _contracts_minor(version: Any) -> int | None:
    """``"contracts/0.11"`` -> 11 (None when unparsable)."""
    try:
        return int(str(version).rsplit(".", 1)[1])
    except (IndexError, ValueError):
        return None


def replay_budget(llm: str | None) -> dict[str, int]:
    """Budget defaults for ``--llm replay:RUN_DIR``: the recorded run's ``max_requests`` and
    ``max_images``. The replay backend answers every recorded reply in one attempt, so for runs whose
    ``contracts_version`` is older than ``"contracts/0.12"`` (transport retries were then charged to the per-run
    request cap) the cap is lowered by the recorded extra attempts, so the replay hits the cap where the recording
    did. {} for other backends; explicit ``--max-requests``/``--max-images`` still win."""
    if not (llm and llm.startswith("replay:")):
        return {}
    rd = Path(llm[len("replay:"):])
    try:
        man = json.loads((rd / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    cfg = man.get("config") or {}
    out: dict[str, int] = {}
    if cfg.get("max_images") is not None:
        out["max_images"] = int(cfg["max_images"])
    if cfg.get("max_requests") is not None:
        mr = int(cfg["max_requests"])
        minor = _contracts_minor(man.get("contracts_version"))
        if minor is not None and minor < 12:
            extra = 0
            try:
                with open(rd / "events.jsonl", encoding="utf-8") as f:
                    for line in f:
                        if '"llm_response"' in line:
                            e = json.loads(line)
                            if e.get("type") == "llm_response":
                                extra += max(0, int((e.get("payload") or {}).get("attempts") or 1) - 1)
            except (OSError, ValueError):
                extra = 0
            mr = max(0, mr - extra)
        out["max_requests"] = mr
    return out


#: Exit codes: 0 answer, 2 no_answer, 3 cancelled, 4 failed, 5 budget refused; 1 usage/setup error.
EXIT_ANSWER, EXIT_ERROR, EXIT_NO_ANSWER, EXIT_CANCELLED, EXIT_FAILED, EXIT_BUDGET = 0, 1, 2, 3, 4, 5


def exit_code(outcome: dict[str, Any] | None) -> int:
    """Map a ``run_finished`` payload (``Engine.outcome``) to the CLI exit code."""
    if not outcome:
        return EXIT_NO_ANSWER
    o = outcome.get("outcome")
    if o == "answer":
        return EXIT_ANSWER
    if o == "cancelled":
        return EXIT_CANCELLED
    if o == "failed":
        return EXIT_FAILED
    if o == "budget_refused" or outcome.get("reason") == "budget refused":
        return EXIT_BUDGET
    return EXIT_NO_ANSWER
