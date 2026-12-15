"""The outcome panel: what the human sees when a run ends, separated by case.

Pure view-model over a :class:`~pcharness.gui.viewmodel.WorkspaceModel` (its ``run_finished`` payload,
the ``answer.json`` the engine wrote, ``handle_info`` and the agent camera poses); no Open3D. The app draws:

- a banner: ``FINISHED`` / ``NO ANSWER`` / ``CANCELLED`` / ``FAILED``, in its colour;
- (1) grounding (find / nearest / ``ground_*`` tasks, or any answer with grounding): grounded points in red in the
  human viewer; per entry the role, the class hypothesis (label or name, else ``unlabelled``), the point count and
  the world AABB drawn as a box with its dimensions (``answer.json`` entries may carry ``source``: a ``prev:`` or
  ``ps:`` handle saved automatically);
- (2) question answering (count, distance, relation, situated QA): the single answer in large text;
- both: confidence and limitations as text; an abstention reads ``The agent abstained: <limitations>``;
- (3) the camera trace: the agent camera path with an ``END`` marker at the final pose (:attr:`OutcomeView.finish_pose`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pcharness.gui.narrate import OUTCOME_BANNERS, fmt_dims, fmt_pct, fmt_pts

#: Banner colours (RGB floats), readable on the panel and on white.
BANNER_RGB = {"FINISHED": (0.10, 0.62, 0.20), "NO ANSWER": (0.92, 0.50, 0.00), "CANCELLED": (0.45, 0.45, 0.50),
              "FAILED": (0.85, 0.10, 0.10)}


def is_grounding_family(family: str | None) -> bool:
    """find, nearest and the referring-expression families (``ground_*``)."""
    return bool(family) and (family in ("find", "nearest") or str(family).startswith("ground_"))


#: Question-answering families (plus the situated-QA benchmark family, matched as "any other non-edit family").
QA_FAMILIES = ("count", "distance", "relation")
EDIT_FAMILIES = ("edit_move", "edit_delete")


def family_of(task_id: str | None) -> str | None:
    """The task family from a public task ID ``<split>-<family>-<hash>`` (None if not in that form)."""
    if not task_id:
        return None
    parts = str(task_id).split("-")
    return parts[1] if len(parts) == 3 else None


@dataclass(frozen=True)
class GroundingEntry:
    """One ``answer.json`` grounding entry for display: ``role``, ``handle``, ``source`` (auto-saved preview or
    candidate, or None), ``hypothesis`` (label/name or ``unlabelled``), ``n_points`` (active), ``box`` (``{"min",
    "max"}`` world metres, or None), ``point_ids`` (run-relative path of the ID file)."""

    role: str
    handle: str
    source: str | None
    hypothesis: str
    n_points: int
    box: dict[str, list[float]] | None
    point_ids: str | None

    @property
    def dims(self) -> list[float] | None:
        """Box size (x, y, z) in metres."""
        if not self.box:
            return None
        return [float(b) - float(a) for a, b in zip(self.box["min"], self.box["max"])]

    def text(self) -> str:
        """``target: 'board' (obj:1), 4,004 points, box 1.34 × 0.05 × 1.26 m``."""
        src = f", auto-saved from {self.source}" if self.source else ""
        box = f", box {fmt_dims(self.dims)}" if self.box else ", no box (no active points)"
        return f"{self.role}: {self.hypothesis} ({self.handle}{src}), {fmt_pts(self.n_points)}{box}"


@dataclass(frozen=True)
class OutcomeView:
    """The outcome panel content (module docstring). ``kind``: ``grounding`` | ``answer`` | ``edit`` | ``none``
    (no answer). ``finish_pose``: the final agent camera (Camera dict) for the END marker."""

    banner: str
    banner_rgb: tuple[float, float, float]
    detail: str
    kind: str
    answer_text: str | None = None
    confidence: float | None = None
    limitations: str | None = None
    abstained: bool = False
    grounding: list[GroundingEntry] = field(default_factory=list)
    finish_pose: dict[str, Any] | None = None
    family: str | None = None

    @property
    def headline(self) -> str:
        """The large text: the answer, the abstention, or why there is none. A referring task (``refer``: only the
        grounding is scored) shows what was grounded instead of the answer text."""
        if self.kind == "refer" and self.answer_text is not None:
            return grounded_text(self.grounding)
        if self.abstained:
            return f"The agent abstained: {self.limitations or 'no reason given'}"
        if self.answer_text is not None:
            return self.answer_text
        return self.detail

    def lines(self) -> list[str]:
        """The panel's smaller lines under the headline."""
        out: list[str] = []
        if self.kind == "refer" and self.answer_text is not None:
            out.append("Only the grounding is scored here (point IoU with the referred object; the verdict appears "
                       "with \"Show ground truth\").")
            if self.answer_text:
                out.append(f"Answer text (not scored): {self.answer_text}")
            if self.abstained:
                out.append(f"The agent abstained: {self.limitations or 'no reason given'}")
        elif self.answer_text is not None and not self.abstained:
            if self.confidence is not None:
                out.append(f"Confidence: {fmt_pct(self.confidence)}")
            if self.limitations:
                out.append(f"Limitations: {self.limitations}")
        if self.grounding:
            out.append("Grounding (red points and boxes in the 3D view):")
            out += [f"  {g.text()}" for g in self.grounding]
        elif self.kind in ("grounding", "refer"):
            out.append("No grounding was given.")
        if self.finish_pose is not None:
            out.append("Camera path: blue (start) -> green -> yellow (end); the yellow ball marks the final view.")
        return out


#: Families whose score is the grounding alone (the referring benchmark tasks, ``bench-refer-<hash>``).
REFER_FAMILIES = ("refer",)


def grounded_text(entries: list[GroundingEntry]) -> str:
    """``Grounded 2 objects (1,234 points) as the target`` / ``Nothing was grounded`` (refer outcome headline)."""
    tgt = [g for g in entries if g.role == "target"] or list(entries)
    if not tgt:
        return "Nothing was grounded (the score is the grounding, so this item is wrong)"
    n = sum(g.n_points for g in tgt)
    role = " as the target" if all(g.role == "target" for g in tgt) else ""
    return f"Grounded {len(tgt)} object{'' if len(tgt) == 1 else 's'} ({fmt_pts(n)}){role}"


def _hypothesis(handle: str, info: dict[str, Any]) -> str:
    e = info.get(handle) or {}
    label, name = e.get("label"), e.get("name")
    if label:
        return f"'{label}'"
    if name and not str(name).startswith("answer_"):
        return f"'{name}'"
    return "unlabelled"


def build_outcome(model: Any, family: str | None = None) -> OutcomeView | None:
    """The outcome view of a finished run (None while it runs). ``family``: the task family if known (from the
    task ID), which picks the case; otherwise grounding entries make it a grounding case."""
    oc = getattr(model, "outcome", None)
    if not oc:
        return None
    o = str(oc.get("outcome") or "failed")
    banner = OUTCOME_BANNERS.get(o, "FAILED")
    from pcharness.gui.narrate import outcome_sentence

    detail = outcome_sentence(oc)
    finish = model.poses[-1] if getattr(model, "poses", None) else None
    ans = getattr(model, "answer", None) or None
    if o != "answer" or ans is None:
        return OutcomeView(banner, BANNER_RGB[banner], detail, "none", finish_pose=finish, family=family)
    info = getattr(model, "handle_info", {}) or {}
    entries = []
    for g in ans.get("grounding") or []:
        h = str(g.get("handle"))
        entries.append(GroundingEntry(str(g.get("role")), h, g.get("source"),
                                      _hypothesis(h, info), int(g.get("n_active", g.get("n_total", 0)) or 0),
                                      g.get("box"), g.get("point_ids")))
    if family in REFER_FAMILIES:
        kind = "refer"
    elif is_grounding_family(family):
        kind = "grounding"
    elif family in EDIT_FAMILIES:
        kind = "edit"
    elif family is not None:         # count, distance, relation, situated QA
        kind = "answer"
    else:
        kind = "grounding" if entries else "answer"
    conf = ans.get("confidence")
    return OutcomeView(banner, BANNER_RGB[banner], detail, kind, str(ans.get("answer", "")),
                       None if conf is None else float(conf), str(ans.get("limitations") or "") or None,
                       bool(ans.get("abstain")), entries, finish, family)


__all__ = ["BANNER_RGB", "REFER_FAMILIES", "GroundingEntry", "OutcomeView", "build_outcome", "family_of",
           "grounded_text"]
