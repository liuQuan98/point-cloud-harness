"""Prompt projection: sections A-H in protocol order, only enabled tools, parseable actions, token budget,
snapshots. Regenerate snapshots with ``PCH_UPDATE_SNAPSHOTS=1 pytest tests/agent/test_agent_prompt.py``."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from pcharness.agent.prompt import (
    TOKEN_TARGET,
    build_system_prompt,
    estimate_tokens,
    listed_tools,
    prompt_actions,
    render_template,
)
from pcharness.runtime.fakes import FakeRegistry
from pcharness.runtime.protocol import parse_action, validate_args
from pcharness.tools import ToolRegistry
from pcharness.tools.protocol_table import SECTION_H_EXAMPLES

SNAP = Path(__file__).parent / "golden"
COMBOS = [("T0", False), ("T0", True), ("T1", False), ("T1", True), ("T2", False)]
HEADINGS = ["## A. Role and observation boundary", "## B. Output contract and termination",
            "## C. Identity, wire forms, frames, freshness", "## D. Reading observations", "## E. Operating rules",
            "## F. Tool reference", "## G. Failure and budget handling", "## H. Worked examples"]


def _prompt(track: str, edit: bool) -> str:
    return build_system_prompt(ToolRegistry.default(track, edit), track, edit)


@pytest.mark.parametrize("track, edit", COMBOS)
def test_sections_in_protocol_order(track, edit):
    p = _prompt(track, edit)
    pos = [p.index(h) for h in HEADINGS]
    assert pos == sorted(pos)
    assert f"## F. Tool reference (track {track}, edit {'on' if edit else 'off'})" in p


@pytest.mark.parametrize("track, edit", COMBOS)
def test_only_enabled_tools(track, edit):
    reg = ToolRegistry.default(track, edit)
    p = build_system_prompt(reg, track, edit)
    enabled = set(listed_tools(reg, track, edit))
    mentioned = set(re.findall(r"`([a-z]+\.[a-z_]+)`", p)) | set(re.findall(r'"tool":"([a-z]+\.[a-z_]+)"', p))
    assert mentioned <= enabled, sorted(mentioned - enabled)
    table = set(re.findall(r"^\| `([a-z_.]+)` \|", p[p.index("## F."):p.index("## G.")], re.M))
    assert table == enabled
    assert ("select.grow" in p) == (track != "T0")  # Stage 2 merged: grow is live in T1+
    assert ("edit.transform" in p) == edit
    assert ("candidate.propose" in p) == (track != "T0")
    assert ("`ps:n/c:k` candidate" in p) == (track != "T0")


@pytest.mark.parametrize("track, edit", COMBOS)
def test_every_prompt_action_parses_and_validates(track, edit):
    reg = ToolRegistry.default(track, edit)
    acts = prompt_actions(build_system_prompt(reg, track, edit))
    assert len(acts) >= 6
    for raw in acts:
        env = parse_action(raw)  # the runtime parser (text + envelope stages)
        validate_args(reg.specs()[env.tool], env.args)
        assert env.tool in listed_tools(reg, track, edit)


@pytest.mark.parametrize("track, edit", COMBOS)
def test_token_estimate_in_target(track, edit):
    n = estimate_tokens(_prompt(track, edit))
    assert TOKEN_TARGET[0] <= n <= TOKEN_TARGET[1], n


def test_t1_edit_examples_are_protocol_section_h_verbatim():
    p = _prompt("T1", True)
    want = SECTION_H_EXAMPLES  # the protocol's section H examples, verbatim
    got = p[p.index("**Example 1"):].strip()
    assert got == want


def test_t0_uses_its_own_example():
    p = _prompt("T0", False)
    assert "candidate.inspect" not in p and "**Example 1: pick, save" in p and "**Example 2: injected" in p
    assert "**Example 3" not in p


def test_deterministic():
    assert _prompt("T1", False) == _prompt("T1", False)


def test_fake_registry_fallback():
    reg = FakeRegistry()
    p = build_system_prompt(reg, "T1", False)
    assert "| `select.pick` |" in p and "edit.delete" not in p
    for raw in prompt_actions(p):
        parse_action(raw)


def test_template_syntax():
    t = "@if T1\n1. a\n@endif\n@if !T1\n1. b\n@endif\n2. c {{tools:x.y,z.w}}\n@if tool:z.w edit\n3. d\n@endif\n"
    assert render_template(t, "T0", False, {"x.y"}) == "1. b\n2. c `x.y`\n"
    assert render_template(t, "T1", True, {"x.y", "z.w"}) == "1. a\n2. c `x.y`, `z.w`\n3. d\n"
    with pytest.raises(ValueError):
        render_template("@if T1\n", "T1", False, set())
    with pytest.raises(ValueError):
        render_template("@if bogus\n@endif\n", "T1", False, set())


@pytest.mark.parametrize("track, edit", [("T0", False), ("T1", False), ("T1", True)])
def test_snapshot(track, edit):
    name = f"prompt_{track}{'_edit' if edit else ''}.md"
    p = _prompt(track, edit)
    path = SNAP / name
    if os.environ.get("PCH_UPDATE_SNAPSHOTS") == "1":
        path.parent.mkdir(exist_ok=True)
        path.write_text(p, encoding="utf-8")
    assert path.read_text(encoding="utf-8") == p, f"prompt changed; review and regenerate {name}"
