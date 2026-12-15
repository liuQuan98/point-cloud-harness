"""Prompt projection of the ``pch/1`` protocol (sections A-H) for one run's track and edit flag.

``build_system_prompt(registry, track, edit)`` assembles, in protocol order:

- A-E and G from the templates in ``pcharness/agent/prompt_templates/`` (protocol wording, with the lines that
  mention tools outside the run's track/flags removed);
- F from :func:`pcharness.tools.promptdoc.render` (generated from the validator's schemas, so the prompt and
  the validator cannot diverge). Registries without prompt metadata get a minimal generated table;
- H from the golden episodes in ``pcharness/testing/golden_cases`` (actions verbatim, so they parse with the
  parser). An example is included only when every tool it uses is enabled.

The projection is what the model reads; the normative tool table is in :mod:`pcharness.tools.protocol_table`.
Template syntax (line based):

- ``@if COND ...`` / ``@endif`` keeps the enclosed lines only when every condition holds. Conditions: ``T1`` (track
  T1 or T2), ``edit``, ``tool:NAME`` (enabled for the run *and* listed in the prompt), ``opt:NAME`` (a run option
  flag: the registry's ``prompt_options``, e.g. ``mask3d`` and ``mask3d_labels`` for the Mask3D conditions;
  the agent loop adds ``composite_first_view``, ``ego_pose``, ``benchmark`` and ``batch``, the action batches), each
  negatable with ``!``;
- ``{{tools:a,b,c}}`` becomes the enabled, listed tools among ``a,b,c`` as a backticked list;
- numbered items (``1.`` ...) are renumbered after filtering; ``{{examples}}`` is replaced by section H's examples;
  ``{{max_batch}}`` by the run's ``max_batch`` (only used in ``opt:batch`` lines).

Token estimate: :func:`pcharness.tools.promptdoc.estimate_tokens` (``ceil(chars / 3.5)``, conservative: no
tokenizer is installed; English markdown is about 4 characters per token for the o200k family).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from pcharness.runtime.batch import BATCH_OPTION, FRONT_END_MAX_BATCH
from pcharness.runtime.protocol import tool_enabled
from pcharness.testing.golden import load_golden
from pcharness.tools import promptdoc

log = logging.getLogger("pcharness.agent")

TEMPLATE_DIR = Path(__file__).resolve().parent / "prompt_templates"
#: Template files in protocol order; ``None`` marks where section F (promptdoc) goes.
SECTIONS: tuple[str | None, ...] = ("A_role.md", "B_output.md", "C_identity.md", "D_observations.md", "E_rules.md",
                                     None, "G_failure.md", "H_examples.md")
#: Prompt option flag of benchmark mode: the answer field follows the task's format
#: instruction exactly. Only with edit off (:func:`build_system_prompt` refuses the combination).
BENCHMARK_OPTION = "benchmark"
#: Prompt option flag set when the run has an observer pose: lists ``view.ego`` and its rule line.
EGO_POSE_OPTION = "ego_pose"
#: Target length of the projection in estimated tokens.
TOKEN_TARGET: tuple[int, int] = (2500, 4000)


@dataclass(frozen=True)
class Example:
    """One section H example: a golden episode (``pcharness/testing/golden_cases/<name>.json``) and its title."""

    golden: str
    title: str
    when: str = ""  #: extra template conditions (space-separated), e.g. ``"!T1"``


#: Section H examples, in order. the protocol's Examples 1 and 2, plus the T0 variant used when candidates are off.
EXAMPLES: tuple[Example, ...] = (
    Example("episode_protocol_h_example1", "inspect, save, grounded answer within what was verified."),
    Example("episode_t0_pick_save_answer", "pick, save, grounded answer within what was verified.", "!T1"),
    Example("episode_protocol_h_example2",
            "injected failure. The stale pick shows what *not* to do; the recovery is the refresh."),
)

#: Lossless rewordings for option variants only (``options`` non-empty, e.g. the Mask3D conditions). When such a
#: variant exceeds ``TOKEN_TARGET[1]``, these ``(old, new)`` replacements are applied in
#: order to the rendered prompt until it fits; an ``old`` that is not present is skipped. Base prompts (no options)
#: are never touched, so they stay byte-identical. Why: T1+edit was at 3995/4000 tokens, so the two Mask3D lines do
#: not fit there otherwise (the cap is kept; the text is trimmed instead). Each pair keeps the information.
OPTION_COMPACTIONS: tuple[tuple[str, str], ...] = ()  # empty: the trims moved into the base templates,
#: so every condition shares the same wording (a clean Mask3D ablation); the hook stays for future variants.

#: Rewordings applied to every ``opt:batch`` variant after rendering, for text generated
#: outside the templates (section F's header comes from :mod:`pcharness.tools.promptdoc`). Empty since the
#: default image caps were removed (the batch wording qualified them); the hook stays.
BATCH_REWORDINGS: tuple[tuple[str, str], ...] = ()
#: Prompt option flag for a run with an image cap or image eviction: section D
#: then names ``images_left`` and the eviction notes. :func:`pcharness.agent.loop.prompt_options` sets it when the
#: engine has an image cap; callers that evict images (``keep_images``) pass it in ``PromptConfig.options``.
IMAGE_LIMITS_OPTION = "image_limits"

_ACTION_TOOL = re.compile(r'"tool"\s*:\s*"([a-z_]+\.[a-z_]+)"')


class _RegistryView:
    """A registry seen with a given track/edit (promptdoc reads ``registry.track``/``registry.edit``)."""

    def __init__(self, registry: Any, track: str, edit: bool, options: tuple[str, ...] = ()) -> None:
        self._r = registry
        self.track = track
        self.edit = bool(edit)
        self.prompt_options = tuple(options)

    def specs(self) -> dict[str, Any]:
        return dict(self._r.specs())

    def enabled_specs(self) -> dict[str, Any]:
        if hasattr(self._r, "enabled_specs"):
            return self._r.enabled_specs(self.track, self.edit)
        return {n: s for n, s in self._r.specs().items() if tool_enabled(s, self.track, self.edit)}

    def prompt_meta(self, name: str) -> Any:
        if hasattr(self._r, "prompt_meta"):
            return self._r.prompt_meta(name)
        from pcharness.tools.specs import PromptMeta

        spec = self._r.specs()[name]
        track = "all" if spec.effects == "final" else ("edit" if name.startswith("edit.") else min(spec.tracks))
        return PromptMeta(track)


def listed_tools(registry: Any, track: str, edit: bool, options: Iterable[str] = ()) -> list[str]:
    """Tools enabled for ``track``/``edit`` and listed in the prompt (backend available; a tool with a
    ``requires_option`` only when that option flag is among ``options``), in section F order."""
    options = tuple(options)
    view = _RegistryView(registry, track, edit, options)
    return [n for n in view.enabled_specs() if promptdoc.is_listed(view.prompt_meta(n), options)]


def _holds(cond: str, track: str, edit: bool, tools: set[str], options: Iterable[str] = ()) -> bool:
    neg = cond.startswith("!")
    c = cond[1:] if neg else cond
    if c == "T1":
        v = track in ("T1", "T2")
    elif c == "edit":
        v = bool(edit)
    elif c.startswith("tool:"):
        v = c[5:] in tools
    elif c.startswith("opt:"):
        v = c[4:] in set(options)
    else:
        raise ValueError(f"unknown template condition {cond!r}")
    return v != neg


def render_template(text: str, track: str, edit: bool, tools: Iterable[str], options: Iterable[str] = ()) -> str:
    """Apply the template syntax (module docstring) for one track/edit/tool set and run option flags."""
    tools = set(tools)
    options = tuple(options)
    out: list[str] = []
    stack: list[bool] = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("@if "):
            stack.append(all(_holds(c, track, edit, tools, options) for c in s[4:].split()))
            continue
        if s == "@endif":
            if not stack:
                raise ValueError("@endif without @if")
            stack.pop()
            continue
        if not all(stack):
            continue
        line = re.sub(r"\{\{tools:([^}]+)\}\}",
                      lambda m: ", ".join(f"`{t}`" for t in m.group(1).split(",") if t in tools), line)
        out.append(line)
    if stack:
        raise ValueError("unclosed @if")
    n = 0
    for i, line in enumerate(out):
        m = re.match(r"^(\d+)\. ", line)
        if m:
            n += 1
            out[i] = f"{n}. " + line[m.end():]
    return "\n".join(out).strip("\n") + "\n"


def example_tools(golden: dict[str, Any]) -> set[str]:
    """Tools used by the actions of a golden episode."""
    return {m.group(1) for s in golden["steps"] for m in _ACTION_TOOL.finditer(s["action_raw"])}


def render_examples(tools: Iterable[str], track: str = "T1", edit: bool = False, options: Iterable[str] = ()) -> str:
    """Section H examples whose tools are all enabled (and whose ``when`` holds): ``**Example n: title**`` then,
    per step, the abbreviated observation (```text) and the complete action (```json), verbatim from
    ``pcharness/testing/golden_cases``."""
    tools = set(tools)
    golden = {c["name"]: c for c in load_golden("episode")}
    blocks = []
    n = 0
    for ex in EXAMPLES:
        ep = golden[ex.golden]
        if not example_tools(ep) <= tools or not all(_holds(c, track, edit, tools, options)
                                                     for c in ex.when.split()):
            continue
        n += 1
        lines = [f"**Example {n}: {ex.title}**", ""]
        for s in ep["steps"]:
            lines += ["```text", s["observation_text"], "```", "```json", s["action_raw"], "```"]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _fallback_tool_doc(view: _RegistryView) -> str:
    """Section F for registries without promptdoc support: the same table format."""
    rows = []
    for name, spec in view.enabled_specs().items():
        meta = view.prompt_meta(name)
        rows.append(f"| `{name}` | {promptdoc.signature(spec, meta)} | {spec.summary.replace('|', chr(92) + '|')} |")
    head = [f"## F. Tool reference (track {view.track}, edit {'on' if view.edit else 'off'})", "",
            "| Tool | Args | Semantics |", "|---|---|---|"]
    return "\n".join(head + rows) + "\n"


def tool_reference(registry: Any, track: str, edit: bool, options: Iterable[str] = ()) -> str:
    """Section F: ``promptdoc.render`` for the run's track, edit flag and option flags."""
    view = _RegistryView(registry, track, edit, tuple(options))
    if hasattr(registry, "prompt_meta"):
        return promptdoc.render(view)
    return _fallback_tool_doc(view)


def build_system_prompt(registry: Any, track: str, edit: bool, options: Iterable[str] | None = None, *,
                        max_batch: int = FRONT_END_MAX_BATCH) -> str:
    """The system prompt: sections A-H in order, for ``track``/``edit`` and the run's option flags (see
    module docstring). ``options`` default to the registry's ``prompt_options`` (none for registries without it),
    so a run without options gets the base prompt byte for byte. ``max_batch`` fills ``{{max_batch}}`` in the
    ``opt:batch`` wording. Deterministic for a given registry,
    track, edit flag, options and ``max_batch``."""
    if options is None:
        options = getattr(registry, "prompt_options", ()) or ()
    options = tuple(options)
    if BENCHMARK_OPTION in options and edit:
        raise ValueError("the benchmark prompt option needs edit off (benchmark episodes never edit)")
    tools = listed_tools(registry, track, edit, options)
    parts = ["# Protocol pch/1 (point-cloud workspace)"]
    for name in SECTIONS:
        if name is None:
            parts.append(tool_reference(registry, track, edit, options).strip("\n"))
            continue
        text = render_template((TEMPLATE_DIR / name).read_text(encoding="utf-8"), track, edit, tools, options)
        if "{{examples}}" in text:
            text = text.replace("{{examples}}", render_examples(tools, track, edit, options))
        text = text.replace("{{max_batch}}", str(int(max_batch)))
        parts.append(text.strip("\n"))
    prompt = "\n\n".join(parts) + "\n"
    if BATCH_OPTION in options:
        for old, new in BATCH_REWORDINGS:
            prompt = prompt.replace(old, new)
    if options:
        prompt = compact_to_fit(prompt)
    log.info("system prompt %s edit=%s options=%s: %d chars, ~%d tokens (target %d-%d)", track, edit,
             ",".join(options) or "-", len(prompt), estimate_tokens(prompt), *TOKEN_TARGET)
    return prompt


def compact_to_fit(prompt: str, cap: int = TOKEN_TARGET[1]) -> str:
    """Apply :data:`OPTION_COMPACTIONS` in order while ``prompt`` is above ``cap`` estimated tokens (only called for
    option variants). Returns the prompt unchanged when it already fits."""
    for old, new in OPTION_COMPACTIONS:
        if estimate_tokens(prompt) <= cap:
            break
        if old in prompt:
            prompt = prompt.replace(old, new, 1)
    return prompt


def estimate_tokens(text: str) -> int:
    """Estimated tokens of ``text`` (``ceil(chars / 3.5)``; see the module docstring)."""
    return promptdoc.estimate_tokens(text)


def prompt_actions(prompt: str) -> list[str]:
    """Every action line of every ```json block in a prompt (each must be one complete ``pch/1`` action; a batch
    example block holds one action per line)."""
    return [ln for block in re.findall(r"```json\n(.*?)\n```", prompt, re.S) for ln in block.split("\n")]


__all__ = ["BATCH_OPTION", "BATCH_REWORDINGS", "BENCHMARK_OPTION", "EGO_POSE_OPTION", "EXAMPLES", "IMAGE_LIMITS_OPTION", "OPTION_COMPACTIONS", "SECTIONS", "TOKEN_TARGET", "build_system_prompt", "compact_to_fit",
           "estimate_tokens", "listed_tools", "prompt_actions", "render_examples", "render_template", "tool_reference"]
