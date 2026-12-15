"""Benchmark mode for one task: the generic engine and agent inputs of an episode. Eval only.

Maps a :class:`~pcharness.eval.bench.tasks.BenchTask` (read duck-typed, attribute or mapping access) onto generic
core features that know nothing about benchmarks:

- a caption task's ``proposal_id`` -> that Mask3D proposal's point ids (the Scan2Cap proposal file of the scene) as
  the engine option ``given`` (:class:`pcharness.runtime.task_inputs.GivenSelection`, "the object to describe");
- a situated task's ``ego_pose`` (``{"position", "yaw_deg"}``, or ``{"position", "rotation"}`` with an
  ``[x, y, z, w]`` quaternion facing +x) -> the engine option ``ego_pose``;
- the prompt option ``benchmark``;
- lenient grounding (invalid grounding handles are dropped, not fatal) and, for referring tasks, scored grounding;
- the answer-format kind used by :func:`pcharness.eval.bench.answer.extract_prediction`;
- the episode budget: the task's ``max_requests`` capped at :data:`REQUEST_CAP`;
- the Mask3D source of the ``mask3d`` proposal scale: ``own`` (masks of the harness's own Mask3D pipeline, cached
  per scene: scores, ScanNet200 labels, the standard post-filter) or ``proposals`` (the Scan2Cap Mask3D proposal file
  of the scene, unscored; the own cache where a scene has no file).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from pcharness.eval.bench.answer import normalize_kind

#: Per-question request cap (the model-visible budget).
REQUEST_CAP = 10
#: Per-episode image budget: None = no harness image cap.
MAX_IMAGES: int | None = None
#: Hidden ceiling of the soft request cap: replies past REQUEST_CAP up to this are allowed (observations then say
#: requests_left 0 plus a note to finish quickly; must_finalize only at the ceiling).
HARD_REQUEST_CAP = 15
#: Prompt option flag of benchmark mode (``pcharness.agent.prompt.BENCHMARK_OPTION``).
BENCHMARK_OPTION = "benchmark"
#: Mask3D sources of the ``mask3d`` proposal scale.
MASK3D_SOURCES = ("own", "proposals")


def _get(task: Any, *names: str, default: Any = None) -> Any:
    """The first present field among ``names`` (attribute or mapping key; dotted names descend)."""
    for name in names:
        cur: Any = task
        ok = True
        for part in name.split("."):
            if isinstance(cur, Mapping) and part in cur:
                cur = cur[part]
            elif not isinstance(cur, Mapping) and hasattr(cur, part):
                cur = getattr(cur, part)
            else:
                ok = False
                break
        if ok and cur is not None:
            return cur
    return default


def ego_pose_of(task: Any) -> Any:
    """The task's observer pose as an :class:`~pcharness.runtime.task_inputs.EgoPose`, or None."""
    from pcharness.runtime.task_inputs import EgoPose

    pose = _get(task, "ego_pose", "pose")
    if pose is None:
        return None
    if isinstance(pose, EgoPose):
        return pose
    if isinstance(pose, Mapping) and "yaw_deg" not in pose and "rotation" in pose:
        return EgoPose.from_quaternion(pose["position"], pose["rotation"])
    return EgoPose.coerce(pose)


def episode_budget(task: Any, max_images: int | None = MAX_IMAGES) -> tuple[int, int | None]:
    """``(max_requests, max_images)``: the task's request budget capped at :data:`REQUEST_CAP`; ``max_images`` None
    means no image cap."""
    want = _get(task, "max_requests", "budget.max_requests", default=REQUEST_CAP)
    return max(1, min(int(want), REQUEST_CAP)), None if max_images is None else int(max_images)


@dataclass
class EpisodeOptions:
    """What one benchmark episode needs besides the scene and the task text.

    ``engine_kw`` (``ego_pose`` / ``given``, ``grounding_lenient`` / ``grounding_scored``) go to
    :class:`pcharness.runtime.Engine`; ``prompt_options`` to ``PromptConfig(options=...)``; ``mask3d`` (a
    ``Mask3DSource`` or None) to ``ToolRegistry(mask3d=...)``; ``config`` is for ``run.json`` (no point ids, no
    answers)."""

    engine_kw: dict[str, Any]
    prompt_options: tuple[str, ...]
    max_requests: int
    max_images: int | None
    answer_kind: str
    mask3d: Any = None
    config: dict[str, Any] = field(default_factory=dict)


def episode_options(task: Any, scene: Any = None, *, proposals_path: str | Path | None = None,
                    proposal_mask3d: str = "off", max_images: int | None = MAX_IMAGES,
                    mask3d_cache_kw: dict[str, Any] | None = None, mask3d_source: str = "own") -> EpisodeOptions:
    """The :class:`EpisodeOptions` of ``task`` on the plain loaded ``scene``.

    ``proposals_path``: the Scan2Cap Mask3D proposal file of the task's scene; needed for a task with a
    ``proposal_id`` and for ``mask3d_source="proposals"``. ``proposal_mask3d``: ``off`` | ``masks`` | ``labels``.
    ``mask3d_cache_kw`` (e.g. ``cache_root``) goes to the own-cache lookup. Raises ValueError when a caption task's
    proposal cannot be resolved (no file, id out of range, empty)."""
    from pcharness.runtime.task_inputs import GIVEN_LABEL, GivenSelection

    kind = normalize_kind(_get(task, "answer_kind", "answer_format", "kind", default="open_qa"))
    engine_kw: dict[str, Any] = {"grounding_lenient": True, "grounding_scored": kind == "refer"}
    config: dict[str, Any] = {"benchmark_mode": True, "answer_kind": kind}
    pose = ego_pose_of(task)
    if pose is not None:
        engine_kw["ego_pose"] = pose
    pid = _get(task, "proposal_id", "given_object.proposal_id", "given.proposal_id")
    if pid is not None:
        from pcharness.segment.mask3d_bundle import proposal_ids, read_bundle_proposals

        if proposals_path is None or not Path(proposals_path).is_file():
            raise ValueError(f"task names proposal {pid} but its proposal file is missing ({proposals_path})")
        try:
            ids = proposal_ids(read_bundle_proposals(proposals_path), int(pid))
        except IndexError as e:
            raise ValueError(str(e)) from None
        if ids.size == 0:
            raise ValueError(f"proposal {pid} is empty")
        engine_kw["given"] = GivenSelection(ids, label=GIVEN_LABEL, source=f"Mask3D proposal {int(pid)}")
    if mask3d_source not in MASK3D_SOURCES:
        raise ValueError(f"mask3d_source must be one of {MASK3D_SOURCES}, got {mask3d_source!r}")
    mask3d = None
    if proposal_mask3d != "off":
        if scene is None:
            raise ValueError("a Mask3D condition needs the plain loaded scene")
        if mask3d_source == "own":
            from pcharness.segment.mask3d_proposals import load_source

            mask3d = load_source(scene, proposal_mask3d, **(mask3d_cache_kw or {}))
        else:
            from pcharness.segment.mask3d_bundle import load_bundle_source

            mask3d = load_bundle_source(scene, proposal_mask3d, proposals_path, **(mask3d_cache_kw or {}))
        config["mask3d"] = {**mask3d.describe(), "mask3d_source": mask3d_source}
    mr, mi = episode_budget(task, max_images)
    return EpisodeOptions(engine_kw=engine_kw, prompt_options=(BENCHMARK_OPTION,), max_requests=mr, max_images=mi,
                          answer_kind=kind, mask3d=mask3d, config=config)


__all__ = ["BENCHMARK_OPTION", "EpisodeOptions", "HARD_REQUEST_CAP", "MASK3D_SOURCES", "MAX_IMAGES", "REQUEST_CAP",
           "ego_pose_of", "episode_budget", "episode_options"]
