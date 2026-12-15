"""Answer extraction for benchmark predictions. Eval only; reads no references.

- :func:`unwrap` strips wrappers only: code fences, an ``Answer:`` / ``Final answer:`` prefix, matching quotes /
  backticks / asterisks, trailing full stops (up to 3 passes; never truncates).
- :func:`parse` adds per-kind rules: captions collapse whitespace; yes/no and multiple choice are only *checked*
  (:func:`parse_yesno`, :func:`parse_choice`), the unwrapped text is what gets scored.
- :func:`extract_prediction` reads a finished run directory (``artifacts/answer.json`` and the grounding artifacts
  the engine wrote) and returns ``{"id", "answer"}``, or for referring segmentation ``{"id", "point_indices",
  "point_groups"}``: the union of the point ids of every grounding with role ``target``, and each such grounding's
  own sorted point ids (one group per grounded object, in answer order). ``abstain: true`` does not blank the
  prediction: the answer text (refer: the target grounding) is used as given and the row adds ``"abstained": true``.
  A run without ``answer.json`` gives None: missing items stay absent from the predictions, never filled.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

_FENCE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?```$", re.S)
_PREFIX = re.compile(r"^\s*(final\s+answer|answer)\s*[:：]\s*", re.I)
_QUOTES = [('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"), ("`", "`"), ("*", "*"), ("**", "**")]

#: Answer-format kinds.
KINDS = ("open_qa", "yesno", "mc", "caption", "refer")
#: Accepted aliases of the kinds (task records may name the task type instead).
KIND_ALIASES = {"qa": "open_qa", "open": "open_qa", "situated_qa": "open_qa", "yes_no": "yesno", "pope": "yesno",
                "mc_coord": "mc", "choice": "mc", "multiple_choice": "mc", "captioning": "caption",
                "grounding": "refer", "segmentation": "refer"}


def unwrap(text: str | None) -> str:
    """Strip wrappers only (see the module docstring)."""
    t = (text or "").strip()
    for _ in range(3):
        before = t
        m = _FENCE.match(t)
        if m:
            t = m.group(1).strip()
        t = _PREFIX.sub("", t).strip()
        for a, b in sorted(_QUOTES, key=lambda q: -len(q[0])):
            if len(t) >= len(a) + len(b) + 1 and t.startswith(a) and t.endswith(b):
                t = t[len(a):len(t) - len(b)].strip()
        t = re.sub(r"[.。]+$", "", t).strip()
        if t == before:
            break
    return t


def parse_choice(text: str) -> str | None:
    """The first standalone letter A-D, or None."""
    m = re.search(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])", text.strip())
    return m.group(1) if m else None


def parse_yesno(text: str) -> str | None:
    """``yes``/``no`` when the text starts with one of them (after punctuation), else None."""
    m = re.match(r"\W*(yes|no)\b", text.strip().lower())
    return m.group(1) if m else None


def normalize_kind(kind: str) -> str:
    """One of :data:`KINDS` (aliases accepted). ValueError otherwise."""
    k = KIND_ALIASES.get(str(kind), str(kind))
    if k not in KINDS:
        raise ValueError(f"unknown answer kind {kind!r}; expected one of {KINDS}")
    return k


def parse(kind: str, raw: str | None) -> tuple[str, str]:
    """``(extracted answer, parse status)``: the extracted answer is what gets scored; the status
    (``valid``/``invalid``) is diagnostic only."""
    k = normalize_kind(kind)
    t = unwrap(raw)
    if k == "yesno":
        return t, "valid" if parse_yesno(t) else "invalid"
    if k == "mc":
        return t, "valid" if parse_choice(t) else "invalid"
    if k == "caption":
        t = re.sub(r"\s+", " ", t).strip()
    return t, "valid" if t else "invalid"


def read_answer(run_dir: str | Path) -> dict[str, Any] | None:
    """The run's ``artifacts/answer.json`` or None when the run gave no answer."""
    p = Path(run_dir) / "artifacts" / "answer.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def target_point_groups(answer: dict[str, Any], run_dir: str | Path) -> list[list[int]]:
    """The sorted point ids of every grounding with role ``target``, one list per grounding, in answer order
    (point ids of the ``scannet_neutral`` scene = PLY vertex rows). Empty groundings are skipped."""
    out: list[list[int]] = []
    for g in answer.get("grounding") or []:
        if g.get("role") != "target" or not g.get("point_ids"):
            continue
        ids = np.load(Path(run_dir) / g["point_ids"], allow_pickle=False).astype(np.int64).reshape(-1)
        if ids.size:
            out.append([int(v) for v in np.unique(ids)])
    return out


def target_point_ids(answer: dict[str, Any], run_dir: str | Path) -> list[int]:
    """Sorted union of :func:`target_point_groups`."""
    groups = target_point_groups(answer, run_dir)
    if not groups:
        return []
    return [int(v) for v in np.unique(np.concatenate([np.asarray(g, dtype=np.int64) for g in groups]))]


def extract_prediction(run_dir: str | Path, item_id: str, kind: str) -> dict[str, Any] | None:
    """The prediction row of one finished episode (module docstring). ``kind``: an answer-format kind or alias."""
    k = normalize_kind(kind)
    ans = read_answer(run_dir)
    if ans is None:
        return None
    flag = {"abstained": True} if ans.get("abstain") else {}   # recorded beside the prediction, never blanking it
    if k == "refer":
        groups = target_point_groups(ans, run_dir)
        union = [int(v) for v in np.unique(np.concatenate([np.asarray(g, dtype=np.int64) for g in groups]))] \
            if groups else []
        return {"id": item_id, "point_indices": union, "point_groups": groups, **flag}
    return {"id": item_id, "answer": parse(k, ans.get("answer"))[0], **flag}


__all__ = ["KINDS", "KIND_ALIASES", "extract_prediction", "normalize_kind", "parse", "parse_choice", "parse_yesno",
           "read_answer", "target_point_groups", "target_point_ids", "unwrap"]
