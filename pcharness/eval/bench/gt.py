"""ScanNet object ground truth at vertex level, for the grounding metrics and the GUI's ground-truth view.

:func:`load_scannet_vertex_gt` reads ``<scan>.aggregation.json`` and ``<scan>_vh_clean_2.0.010000.segs.json`` under
the ScanNet scans root of the data configuration (``roots()["scannet_scans"]``) and gives every ``vh_clean_2`` vertex
its aggregation ``objectId`` (the object id of ScanRefer / Multi3DRefer / Scan2Cap). The ``scannet`` and
``scannet_neutral`` adapters load those vertices in file order without voxelisation, so a vertex row is a scene point
id. Read-only; nothing here is shown to the agent.
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pcharness.data import roots


class GTError(RuntimeError):
    """Ground-truth files are missing or inconsistent."""


def scannet_scene_dir(scene_name: str, profile: str | None = None) -> Path:
    """``roots()["scannet_scans"] / scene_name``."""
    return roots(profile)["scannet_scans"] / scene_name


@dataclass(frozen=True, eq=False)
class ScanNetVertexGT:
    """Vertex-level ScanNet GT. ``vertex_object``: int64[V], aggregation ``objectId`` per ``vh_clean_2`` vertex
    (-1 = none). ``labels``: objectId -> raw category (lower case)."""

    scene_name: str
    n_vertices: int
    vertex_object: np.ndarray
    labels: dict[int, str]

    def object_rows(self, object_id: int) -> np.ndarray:
        """Vertex rows of ``object_id`` (sorted; empty if unknown)."""
        return np.flatnonzero(self.vertex_object == int(object_id)).astype(np.int64)


@functools.lru_cache(maxsize=8)
def load_scannet_vertex_gt(scene_name: str, profile: str | None = None) -> ScanNetVertexGT:
    """Parse ``<scene>.aggregation.json`` and ``<scene>_vh_clean_2.0.010000.segs.json`` (read-only). Vertices in
    several groups (rare) keep the first group in file order."""
    d = scannet_scene_dir(scene_name, profile)
    seg_p = d / f"{scene_name}_vh_clean_2.0.010000.segs.json"
    agg_p = d / f"{scene_name}.aggregation.json"
    if not seg_p.exists() or not agg_p.exists():
        raise GTError(f"ScanNet GT files missing for {scene_name} under {d}")
    with open(seg_p, encoding="utf-8") as f:
        seg = np.asarray(json.load(f)["segIndices"], dtype=np.int64)
    with open(agg_p, encoding="utf-8") as f:
        groups = json.load(f)["segGroups"]
    vobj = np.full(seg.size, -1, dtype=np.int64)
    labels: dict[int, str] = {}
    for g in groups:
        oid = int(g.get("objectId", g.get("id")))
        labels[oid] = str(g.get("label", "unknown")).strip().lower()
        m = np.isin(seg, np.asarray(g["segments"], dtype=np.int64)) & (vobj < 0)
        vobj[m] = oid
    vobj.flags.writeable = False
    return ScanNetVertexGT(scene_name, int(seg.size), vobj, labels)


__all__ = ["GTError", "ScanNetVertexGT", "load_scannet_vertex_gt", "scannet_scene_dir"]
