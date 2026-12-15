"""Prompt variants: the ``opt:`` template flags, the Mask3D lines (masks / labels conditions), the token cap for
every variant, byte-identical base prompts, and the snapshots ``prompt_T1_m3d.md`` / ``prompt_T1_m3d_labels.md``.
Regenerate the snapshots with ``PCH_UPDATE_SNAPSHOTS=1``."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from pcharness.agent.prompt import (
    OPTION_COMPACTIONS,
    TOKEN_TARGET,
    build_system_prompt,
    compact_to_fit,
    estimate_tokens,
    prompt_actions,
    render_template,
)
from pcharness.runtime.protocol import parse_action, validate_args
from pcharness.segment.mask3d import from_arrays
from pcharness.segment.mask3d_proposals import Mask3DSource
from pcharness.testing.mask3d import fake_mask_arrays
from pcharness.tools import ToolRegistry

SNAP = Path(__file__).parent / "golden"
OPTS = {"m3d": ("mask3d",), "m3d_labels": ("mask3d", "mask3d_labels")}
LABEL_LINE = "predicted_class"
MASK_LINE = "`mask3d`: learned masks (Mask3D)"


def _source(mode: str) -> Mask3DSource:
    arrays = fake_mask_arrays([[0, 1, 2]], [0.9], [0], label_names=["thing"], fingerprint="f" * 64, n_points=10)
    return Mask3DSource(mode, from_arrays(arrays))


def _prompt(track: str, edit: bool, cond: str | None) -> str:
    reg = ToolRegistry(track, edit, mask3d=None if cond is None else _source("masks" if cond == "m3d" else "labels"))
    return build_system_prompt(reg, track, edit)


@pytest.mark.parametrize("track, edit", [("T1", False), ("T1", True), ("T2", False), ("T2", True)])
@pytest.mark.parametrize("cond", ["m3d", "m3d_labels"])
def test_every_mask3d_variant_within_cap(track, edit, cond):
    p = _prompt(track, edit, cond)
    n = estimate_tokens(p)
    assert TOKEN_TARGET[0] <= n <= TOKEN_TARGET[1], (track, edit, cond, n)
    assert MASK_LINE in p and '\\|"mask3d"' in p
    assert (LABEL_LINE in p) == (cond == "m3d_labels")
    for raw in prompt_actions(p):
        env = parse_action(raw)
        validate_args(ToolRegistry(track, edit).specs()[env.tool], env.args)


@pytest.mark.parametrize("track, edit", [("T0", False), ("T0", True), ("T1", False), ("T1", True), ("T2", False)])
def test_base_prompts_byte_identical(track, edit):
    """No source, a source whose masks are missing, or an off source: the base prompt, byte for byte."""
    base = build_system_prompt(ToolRegistry.default(track, edit), track, edit)
    for src in (None, Mask3DSource("masks", None, "no masks"), Mask3DSource("off")):
        assert build_system_prompt(ToolRegistry(track, edit, mask3d=src), track, edit) == base
    assert "mask3d" not in base and "Mask3D" not in base


def test_t0_never_offers_mask3d():
    reg = ToolRegistry("T0", False, mask3d=_source("labels"))
    assert reg.prompt_options == ()
    assert "mask3d" not in build_system_prompt(reg, "T0", False)


def test_mask3d_lines_are_short_and_only_additions_in_t1():
    """T1 without edit: the variant is the base prompt plus the enum entry and at most 2 short lines."""
    base = _prompt("T1", False, None)
    for cond, n_lines in (("m3d", 1), ("m3d_labels", 2)):
        p = _prompt("T1", False, cond)
        added = [ln for ln in p.splitlines() if ln not in base.splitlines()]
        new_rows = [ln for ln in added if ln.startswith("| `candidate.propose`")]
        text = [ln for ln in added if not ln.startswith("|")]
        assert len(new_rows) == 1 and len(text) == n_lines and all(len(ln) <= 120 for ln in text)
        assert p.replace('\\|"mask3d"', "").replace("\n".join(text) + "\n", "") == base


def test_option_variants_differ_from_base_only_by_the_mask3d_text():
    """No per-variant compactions. Every condition shares the base wording, so the Mask3D ablation changes nothing but
    the Mask3D lines and the scale option."""
    assert OPTION_COMPACTIONS == ()
    for edit in (False, True):
        base = _prompt("T1", edit, None)
        for cond in ("m3d", "m3d_labels"):
            p = _prompt("T1", edit, cond)
            assert compact_to_fit(p) == p
            stripped = "\n".join(line for line in p.replace('\\|"mask3d"', "").splitlines()
                                 if MASK_LINE not in line and LABEL_LINE not in line)
            assert stripped == base.rstrip("\n") or stripped + "\n" == base, (edit, cond)


def test_option_template_syntax():
    t = "@if T1\n1. a\n@if opt:x\n   x line\n@endif\n@if !opt:x\n   no x\n@endif\n@endif\n"
    assert render_template(t, "T1", False, set()) == "1. a\n   no x\n"
    assert render_template(t, "T1", False, set(), ("x",)) == "1. a\n   x line\n"
    assert render_template(t, "T0", False, set(), ("x",)) == "\n"


@pytest.mark.parametrize("cond", ["m3d", "m3d_labels"])
def test_snapshot(cond):
    name = f"prompt_T1_{cond}.md"
    p = _prompt("T1", False, cond)
    path = SNAP / name
    if os.environ.get("PCH_UPDATE_SNAPSHOTS") == "1":
        path.write_text(p, encoding="utf-8")
    assert path.read_text(encoding="utf-8") == p, f"prompt changed; review and regenerate {name}"

