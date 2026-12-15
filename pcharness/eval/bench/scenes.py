"""Benchmark scenes: neutral scene references and per-vertex ScanNet instance ids. Eval only.

Benchmark tasks load ScanNet scans through the core ``scannet_neutral`` adapter
(:class:`pcharness.data.scannet.NeutralScanNetAdapter`): every ``_vh_clean_2.ply`` vertex in file order,
axis-aligned, no voxelisation, so a point index is a PLY vertex row and matches :func:`instance_gt`, the ScanNet
object ids and the Scan2Cap Mask3D proposals. The agent sees only the neutral id ``scene-<10 hex>``; the scan id
stays on the evaluator side (:func:`scan_of`).

:func:`instance_gt` is the ScanNet object id of every vertex: the ``objectId`` of the ``<scan>.aggregation.json``
segment group whose ``segments`` contain the vertex's ``segIndices`` entry (``<scan>_vh_clean_2.0.010000.segs.json``),
else -1.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from pcharness.data import roots
from pcharness.data.scannet import NEUTRAL_RE, neutral_scene_id, scan_of_neutral

ADAPTER = "scannet_neutral"


def scene_ref(scan: str) -> dict[str, Any]:
    """The agent-safe ``scene_ref`` of a ScanNet scan (``{"adapter", "scene_id", "load_opts"}``)."""
    return {"adapter": ADAPTER, "scene_id": neutral_scene_id(scan), "load_opts": {}}


def scan_of(ref: str | dict[str, Any]) -> str:
    """The ScanNet scan id of a neutral ``scene_ref`` or neutral id (evaluator side only)."""
    sid = ref["scene_id"] if isinstance(ref, dict) else str(ref)
    if isinstance(ref, dict) and ref.get("adapter") != ADAPTER:
        raise ValueError(f"not a benchmark scene_ref: {ref}")
    return scan_of_neutral(sid.partition(":")[2] if ":" in sid else sid)


def load_scene(scan: str, profile: str | None = None) -> Any:
    """The scan as benchmark tasks load it (a ``LoadedScene`` under its neutral id)."""
    from pcharness.data import load_scene as _load

    return _load(ADAPTER, neutral_scene_id(scan), profile=profile)


def instance_gt(scan: str, scans_root: str | os.PathLike | None = None, profile: str | None = None) -> np.ndarray:
    """int64 ScanNet object id per ``_vh_clean_2.ply`` vertex (-1: in no object), see the module docstring."""
    d = Path(scans_root if scans_root is not None else roots(profile)["scannet_scans"]) / scan
    seg = np.asarray(json.loads((d / f"{scan}_vh_clean_2.0.010000.segs.json").read_text(encoding="utf-8"))
                     ["segIndices"], dtype=np.int64)
    agg = json.loads((d / f"{scan}.aggregation.json").read_text(encoding="utf-8"))
    seg_to_obj: dict[int, int] = {}
    for g in agg["segGroups"]:
        for s in g["segments"]:
            seg_to_obj.setdefault(int(s), int(g["objectId"]))
    out = np.full(len(seg), -1, dtype=np.int64)
    if seg_to_obj:
        keys = np.fromiter(seg_to_obj, dtype=np.int64)
        vals = np.fromiter(seg_to_obj.values(), dtype=np.int64)
        order = np.argsort(keys)
        keys, vals = keys[order], vals[order]
        pos = np.clip(np.searchsorted(keys, seg), 0, len(keys) - 1)
        hit = keys[pos] == seg
        out[hit] = vals[pos[hit]]
    return out


def object_points(scan: str, object_ids: list[int], scans_root: str | os.PathLike | None = None,
                  profile: str | None = None) -> dict[int, np.ndarray]:
    """``{object id: sorted vertex indices}`` of the given ScanNet objects (empty arrays for unknown ids)."""
    inst = instance_gt(scan, scans_root, profile)
    return {int(o): np.flatnonzero(inst == int(o)) for o in object_ids}


__all__ = ["ADAPTER", "NEUTRAL_RE", "instance_gt", "load_scene", "object_points", "scan_of", "scene_ref"]
