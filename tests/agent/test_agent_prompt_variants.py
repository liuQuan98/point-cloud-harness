"""Prompt checks: every variant, including the batch and image-limit flags, within the 4,000-token cap; the unlimited
prompt carries no image-cap wording; and no GT, role or edit word reaches the agent through the system prompt, the tool
texts or ``o:0`` (the leak word list). No LLM."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from pcharness.agent.prompt import (
    BENCHMARK_OPTION,
    EGO_POSE_OPTION,
    IMAGE_LIMITS_OPTION,
    TOKEN_TARGET,
    build_system_prompt,
    estimate_tokens,
)
from pcharness.runtime.batch import BATCH_OPTION
from pcharness.tools import ToolRegistry
from pcharness.tools.specs import TOOL_SPECS


def _variants():
    for track in ("T0", "T1", "T2"):
        for edit in (False, True):
            for m3d in [()] if track == "T0" else [(), ("mask3d",), ("mask3d", "mask3d_labels")]:
                for comp in ((), ("composite_first_view",)):
                    for ego in ((), (EGO_POSE_OPTION,)):
                        for bench in ((), (BENCHMARK_OPTION,)):
                            if bench and edit:
                                continue
                            for batch in ((), (BATCH_OPTION,)):
                                for lim in ((), (IMAGE_LIMITS_OPTION,)):
                                    yield track, edit, m3d + comp + ego + bench + batch + lim


VARIANTS = list(_variants())
#: Image-cap / budget / eviction wording that an unlimited run's prompt must not carry.
CAP_WORDS = ("maximum per observation", "images_left", "evicted", "image budget", "most per action", "not_shown")


@pytest.mark.parametrize("track, edit, opts", VARIANTS, ids=["-".join((t, "e" if e else "") + o) for t, e, o in VARIANTS])
def test_every_variant_within_cap_and_cap_wording_only_with_limits(track, edit, opts):
    p = build_system_prompt(ToolRegistry(track, edit), track, edit, opts)
    assert TOKEN_TARGET[0] <= estimate_tokens(p) <= TOKEN_TARGET[1], (track, edit, opts, estimate_tokens(p))
    if IMAGE_LIMITS_OPTION not in opts:
        assert not [w for w in CAP_WORDS if w in p]
    else:
        assert "images_left" in p and "evicted" in p


def test_ttl_and_duplicate_and_bare_ego_wording():
    p = build_system_prompt(ToolRegistry("T1", False), "T1", False, (BATCH_OPTION, EGO_POSE_OPTION))
    assert "Previews expire 3 observations after creation." in p and "3 actions" not in p
    assert "Never repeat an action in one reply; each runs once." in p and '`"ego"` (task pose)' in p
    assert '(0..12)' in p                                                   # the grounding cap
    base = build_system_prompt(ToolRegistry("T1", False), "T1", False)
    assert "runs once" not in base and '`"ego"` (task pose)' not in base


# ------------------------------------------------------------------------------------------------ GT leak words

#: Words that would reveal ground truth, the answer key, a role assignment or an edited scene (). Whole words,
#: case-insensitive. "target" and "given" are role words too, but the protocol uses them legitimately (the grounding
#: role "target", a camera's "target", the task's given object); their GT forms are listed instead.
LEAK_WORDS = ("gt", "answer key", "answer_key", "ground_truth", "groundtruth", "gt_target", "target_ids",
              "target_id", "given_by_task", "edited", "recolor", "recolour", "recolored", "flipped", "mirrored",
              "counterfactual", "trueorig", "instance id", "object id", "instance_id", "label map", "segmentation")
#: Allowed mentions: the protocol's own disclaimers.
ALLOWED = ("not ground truth",)


def leaks(text: str) -> list[str]:
    low = text.lower()
    for ok in ALLOWED:
        low = low.replace(ok, " ")
    hits = [w for w in LEAK_WORDS if re.search(rf"(?<![a-z0-9_]){re.escape(w)}(?![a-z0-9_])", low)]
    if re.search(r"(?<![a-z0-9_])ground truth(?![a-z0-9_])", low):
        hits.append("ground truth")
    return hits


def test_leak_word_list_catches_role_and_edit_words():
    assert leaks('{"gt_target": [1, 2]}') == ["gt_target"]
    assert leaks("the edited scene") == ["edited"] and leaks("GT box") == ["gt"]
    assert leaks("this is the ground truth") == ["ground truth"]
    assert leaks("evidence, not ground truth; role target; camera target; the given object") == []


@pytest.mark.parametrize("track, edit, opts", [v for v in VARIANTS if IMAGE_LIMITS_OPTION not in v[2]][::7])
def test_no_leak_words_in_prompts(track, edit, opts):
    assert leaks(build_system_prompt(ToolRegistry(track, edit), track, edit, opts)) == []


def test_no_leak_words_in_tool_texts():
    for name, spec in TOOL_SPECS.items():
        assert leaks(f"{spec.summary} {spec.semantics} {json.dumps(spec.args_schema)}") == [], name


@pytest.mark.parametrize("first_view", ["default", "composite_a"])
def test_no_leak_words_in_o0(run_dir, first_view):
    import sys

    from pcharness.render import Renderer
    from pcharness.runtime import Engine
    from pcharness.runtime.task_inputs import EgoPose, GivenSelection
    from pcharness.scene import SceneStore

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from tl_helpers import RED, scene

    eng = Engine(SceneStore(scene(), seed=0), Renderer(), ToolRegistry.default("T1", False), run_dir,
                 first_view=first_view, ego_pose=EgoPose((1.0, 1.0, 0.0), 30.0),
                 given=GivenSelection(np.asarray(RED), label="the object to describe", source="bundle proposal 3"),
                 max_batch=4)
    o0 = eng.initial_observation("Describe the given object.")
    assert leaks(o0.to_json()) == [], leaks(o0.to_json())
    assert "max_per_obs" not in o0.scene_card["image_policy"]           # no "max 2 images"
    assert o0.budget.images_left is None
