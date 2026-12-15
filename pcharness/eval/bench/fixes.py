"""Shipped corrections to two benchmarks (files in ``pcharness/eval/bench/fixes/``). Eval only.

RelSpatialQA template fix (``relspatialqa_fix.json``)
    ScanReQA's ``Rel_SpatialQA.json`` contains 11 items whose question or answer repeats the object phrase (a
    template appended the object to a reversed relation that already ended with it) and one group of 2 items that is
    not a spatial relation. :func:`apply_relspatialqa_fix` corrects the 11 and drops the 2 at load time; the upstream
    file is never modified. Before anything is applied, every listed item must still carry its recorded upstream
    question and answers, and the upstream file's sha256 must match the recorded one (``check_sha256``).

3D-POPE label check (``pope_label_suspect.json``)
    A 3D-POPE "no" item asks about a ScanNet200 category its generator considered absent from the scan. Some of those
    categories are annotated in the scan's own ScanNet aggregation file. The rule: an item is ``label_suspect`` when
    its label is "no", its question ``Are there any <X> in the room?`` names a ScanNet200 category exactly (``<X>``
    is the category name, or its English plural formed on the last word), and some segment group of the scan's
    ``<scan>.aggregation.json`` carries exactly that label. Near-synonyms are not flagged. The official labels are
    kept; the flag lets 3D-POPE be reported on all items and on the items without the flag. :func:`pope_suspects`
    recomputes the list from the aggregation files and :data:`SCANNET200_FILE`; :func:`pope_suspect_ids` reads the
    shipped list.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent
FIX_DIR = HERE / "fixes"
RELSPATIALQA_FIX = FIX_DIR / "relspatialqa_fix.json"
POPE_SUSPECT_FILE = FIX_DIR / "pope_label_suspect.json"
#: The 200 ScanNet200 category names, one per line, in the benchmark's label order.
SCANNET200_FILE = HERE / "meta" / "scannet200_classes.txt"


def sha256_file(path: str | os.PathLike) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ RelSpatialQA
def apply_relspatialqa_fix(rows: list[dict[str, Any]], *, upstream: str | os.PathLike | None = None,
                           fix: str | os.PathLike | None = None, check_sha256: bool = True) -> list[dict[str, Any]]:
    """``rows`` of ``Rel_SpatialQA.json`` with the fix applied (new dicts; ``rows`` is not modified). Corrected
    items get ``"fix": {"file", "sha256"}`` (the fix file). Raises ValueError when the upstream file's sha256
    differs (``check_sha256`` with ``upstream`` given) or a listed item is missing or no longer has its recorded
    upstream question and answers."""
    fpath = Path(fix) if fix is not None else RELSPATIALQA_FIX
    fx = json.loads(fpath.read_text(encoding="utf-8"))
    if check_sha256 and upstream is not None:
        got = sha256_file(upstream)
        if got != fx["upstream_sha256"]:
            raise ValueError(f"{upstream}: sha256 {got} differs from the file the RelSpatialQA fix was made for "
                             f"({fx['upstream_sha256']}); check the download")
    by = {str(r["question_id"]): r for r in rows}
    for i, e in [*fx["replace"].items(), *fx["drop"].items()]:
        r = by.get(i)
        if r is None or {"question": r["question"], "answers": r["answers"]} != e["original"]:
            raise ValueError(f"RelSpatialQA fix: item {i} is missing or differs from its recorded upstream values")
    prov = {"file": fpath.name, "sha256": sha256_file(fpath)}
    out = []
    for r in rows:
        i = str(r["question_id"])
        if i in fx["drop"]:
            continue
        if i in fx["replace"]:
            e = fx["replace"][i]
            r = {**r, **{k: e[k] for k in ("question", "answers") if k in e}, "fix": prov}
        else:
            r = dict(r)
        out.append(r)
    return out


# ------------------------------------------------------------------------------------------------ 3D-POPE
@lru_cache(maxsize=1)
def scannet200_classes() -> tuple[str, ...]:
    """The ScanNet200 category names (:data:`SCANNET200_FILE`)."""
    names = tuple(s.strip() for s in SCANNET200_FILE.read_text(encoding="utf-8").splitlines() if s.strip())
    if len(names) != 200 or len(set(names)) != 200:
        raise ValueError(f"{SCANNET200_FILE}: expected 200 distinct names, got {len(names)}")
    return names


#: Plurals that the suffix rules do not form.
IRREGULAR_PLURALS = {"mouse": "mice", "person": "people", "case of water bottles": "cases of water bottles"}


def plural_forms(name: str) -> list[str]:
    """English plural forms of a category name, formed on its last word (``"trash can"`` -> ``["trash cans"]``)."""
    *head, last = name.split()
    if last.endswith("fe"):
        tails = [last[:-2] + "ves"]
    elif last.endswith("f"):
        tails = [last[:-1] + "ves", last + "s"]
    elif last.endswith(("s", "x", "ch", "sh")):
        tails = [last + "es", last]            # "glasses", and nouns already plural ("clothes", "blinds")
    elif last.endswith("y") and len(last) > 1 and last[-2] not in "aeiou":
        tails = [last[:-1] + "ies"]
    else:
        tails = [last + "s"]
    forms = [" ".join([*head, t]) for t in tails]
    if name in IRREGULAR_PLURALS:
        forms.append(IRREGULAR_PLURALS[name])
    return forms


@lru_cache(maxsize=1)
def noun_to_category() -> dict[str, str]:
    """``{noun phrase: ScanNet200 category}``: every category name maps to itself, then its plural forms map to it
    unless the phrase is already taken (categories in label order)."""
    names = scannet200_classes()
    out = {n: n for n in names}
    for n in names:
        for f in plural_forms(n):
            out.setdefault(f, n)
    return out


#: The 3D-POPE label check in one paragraph (written into :data:`POPE_SUSPECT_FILE`).
POPE_RULE = ("label_suspect marks 3D-POPE (ScanNet200, template 1) items whose official label is \"no\" although "
             "the category is annotated in the scan: the question 'Are there any <X> in the room?' names a "
             "ScanNet200 category exactly (<X> is the category name or its English plural formed on the last word) "
             "and some segment group of the scan's ScanNet <scan>.aggregation.json carries exactly that label. "
             "Near-synonyms are not flagged. The official labels are kept; 3D-POPE is reported on all items and on "
             "the items without the flag. Recompute with pcharness.eval.bench.fixes.pope_suspects.")


_POPE_Q = re.compile(r"^Are there any (.+) in the room\?$")


def pope_category(question: str) -> str | None:
    """The ScanNet200 category a 3D-POPE question names exactly, or None."""
    m = _POPE_Q.match(question.strip())
    return noun_to_category().get(m.group(1)) if m else None


def scan_labels(scans_root: str | os.PathLike, scan: str) -> set[str]:
    """The segment-group labels of ``<scans_root>/<scan>/<scan>.aggregation.json``."""
    p = Path(scans_root) / scan / f"{scan}.aggregation.json"
    return {str(g.get("label")) for g in json.loads(p.read_text(encoding="utf-8"))["segGroups"]}


def pope_suspects(rows: Iterable[dict[str, Any]], scans_root: str | os.PathLike | None = None,
                  profile: str | None = None) -> list[str]:
    """Ids of the ``label_suspect`` items among 3D-POPE ground-truth rows (``id``, ``scene``, ``question``,
    ``label``), by the rule in the module docstring, in row order. ``scans_root`` defaults to the configured
    ``scannet_scans``."""
    if scans_root is None:
        from pcharness.data import roots

        scans_root = roots(profile)["scannet_scans"]
    labels: dict[str, set[str]] = {}
    out = []
    for r in rows:
        if r["label"] != "no":
            continue
        cat = pope_category(r["question"])
        if cat is None:
            continue
        s = r["scene"]
        if s not in labels:
            labels[s] = scan_labels(scans_root, s)
        if cat in labels[s]:
            out.append(str(r["id"]))
    return out


@lru_cache(maxsize=1)
def _shipped_pope() -> dict[str, Any]:
    return json.loads(POPE_SUSPECT_FILE.read_text(encoding="utf-8"))


def pope_suspect_ids() -> list[str]:
    """The shipped ``label_suspect`` ids (:data:`POPE_SUSPECT_FILE`)."""
    return list(_shipped_pope()["ids"])


def pope_suspect_doc(ids: list[str], rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """The content of :data:`POPE_SUSPECT_FILE` for ``ids`` (counts per 3D-POPE sampling type from ``rows``)."""
    kind = {str(r["id"]): r["type"] for r in rows}
    return {"_doc": POPE_RULE, "count": len(ids), "by_type": dict(Counter(kind[i] for i in ids)), "ids": list(ids)}


__all__ = ["IRREGULAR_PLURALS", "POPE_RULE", "POPE_SUSPECT_FILE", "RELSPATIALQA_FIX", "SCANNET200_FILE",
           "apply_relspatialqa_fix", "noun_to_category", "plural_forms", "pope_category", "pope_suspect_doc",
           "pope_suspect_ids", "pope_suspects", "scan_labels", "scannet200_classes", "sha256_file"]
