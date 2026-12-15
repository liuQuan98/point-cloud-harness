"""Tool configurations of benchmark episodes.

Every benchmark episode runs track T1 with edit off; the configuration differs only in whether Mask3D proposals are
available as ``candidate.propose`` scale ``"mask3d"``:

======================  ==========  ===============================================================================
name                    Mask3D      tools
======================  ==========  ===============================================================================
``full_t1``             off         every T1 tool
``full_t1_m3d``         masks       every T1 tool plus ``candidate.propose scale:"mask3d"`` (masks and scores only)
``full_t1_m3d_labels``  labels      as ``full_t1_m3d`` plus Mask3D's predicted class names (model output)
======================  ==========  ===============================================================================

The runner loads the plain scene's Mask3D masks and hands them to the tool registry; the system prompt gains the
mask3d option lines. ``to_dict`` is recorded in ``experiment.json`` and each run's ``run.json``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Baseline:
    """One tool configuration: the capability track and the Mask3D condition (``off`` | ``masks`` | ``labels``)."""

    name: str
    number: int
    track: str
    note: str = ""
    proposal_mask3d: str = "off"

    def to_dict(self) -> dict[str, Any]:
        """JSON form (recorded in ``experiment.json`` and each run's ``run.json``)."""
        d = {"name": self.name, "number": self.number, "track": self.track, "allow": None, "remove": [],
             "script_only": [], "note": self.note}
        if self.proposal_mask3d != "off":
            d["proposal_mask3d"] = self.proposal_mask3d
        return d


BASELINES: dict[str, Baseline] = {b.name: b for b in (
    Baseline("full_t1", 4, "T1", note="every T1 tool"),
    Baseline("full_t1_m3d", 8, "T1", proposal_mask3d="masks",
             note="every T1 tool plus Mask3D proposals (scale mask3d; masks and scores, no class names)"),
    Baseline("full_t1_m3d_labels", 9, "T1", proposal_mask3d="labels",
             note="every T1 tool plus Mask3D proposals with predicted class names (model output, not GT)"),
)}


def get_baseline(name: str) -> Baseline:
    """The configuration ``name``. Raises KeyError for an unknown name."""
    if name not in BASELINES:
        raise KeyError(f"unknown baseline {name!r}; known: {sorted(BASELINES)}")
    return BASELINES[name]


def baseline_registry(baseline: Baseline, edit: bool = False, seed: int = 0, mask3d: Any = None) -> Any:
    """The ``ToolRegistry`` of ``baseline``. ``mask3d`` (a ``pcharness.segment.mask3d_proposals.Mask3DSource``) is
    used only by a Mask3D configuration, and its mode must match ``baseline.proposal_mask3d``."""
    from pcharness.tools import ToolRegistry

    if baseline.proposal_mask3d == "off":
        mask3d = None
    elif mask3d is None or mask3d.mode != baseline.proposal_mask3d:
        raise ValueError(f"baseline {baseline.name} needs a Mask3D source in mode {baseline.proposal_mask3d!r}")
    return ToolRegistry(baseline.track, edit, seed=seed, mask3d=mask3d)


__all__ = ["BASELINES", "Baseline", "baseline_registry", "get_baseline"]
