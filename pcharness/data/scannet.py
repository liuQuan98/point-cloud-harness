"""ScanNet v2 adapters (raw ``scans/<scene>/`` tree): ``scannet`` (scan ids) and ``scannet_neutral`` (neutral ids,
see :class:`NeutralScanNetAdapter`).

Points are the vertices of ``<scene>_vh_clean_2.ply`` (positions + RGB), **all of them** by default, in file order:
canonical ID ``i`` is PLY vertex ``source_index[i]``. This is the same vertex order as
``_vh_clean_2.labels.ply`` and ``_vh_clean_2.0.010000.segs.json`` ``segIndices`` (checked on scene0011_00:
237,360 vertices in all three, identical positions in ``labels.ply``; open3d's ``read_triangle_mesh`` gives the
same order too). Units are metres and ScanNet is already +Z up.

Frame decision (``aligned=True``, the default): ``world = axisAlignment @ source``, where ``axisAlignment`` is the
4x4 matrix in ``<scene>.txt`` (a rotation about +Z plus a translation that puts the floor near z=0 and the room's
walls along the axes). ``source_to_world`` records that matrix; ``aligned=False`` keeps the raw scan frame
(identity). A scene without an ``axisAlignment`` line (none of the 1513 ``scans/`` scenes of ScanNet v2; the
``scans_test`` scenes) falls back to identity and records ``meta["axis_alignment"] = "absent"``.

Evidence that ScanRefer / Nr3D GT boxes live in this aligned frame:

- ScanRefer and Nr3D annotations carry no boxes, only the ScanNet object ID (ScanRefer ``object_id``, Nr3D
  ``target_id``) = the ``objectId`` of a ``segGroup`` in ``<scene>.aggregation.json``. Consumers build boxes from
  the vertices of that object.
- This codebase's copies come from the LL3DA pipeline (``LL3DA/data/scannet/load_scannet_data.py``), which applies
  ``axisAlignment`` to the ``_vh_clean_2.ply`` vertices and saves ``_aligned_vert.npy`` and
  ``_aligned_bbox.npy`` (rows ``cx, cy, cz, dx, dy, dz, label, objectId``); its ScanRefer/Nr3D datasets
  (``LL3DA/datasets/scannet_base_dataset.py``) load the ``_aligned_*`` files. ScanRefer's reference code and
  ReferIt3D (``apply_global_alignment=True``) use the aligned frame as well.
- On scene0011_00, the axis-aligned box of each object's vertices after ``axisAlignment`` reproduces all 27 rows of
  LL3DA's ``scene0011_00_aligned_bbox.npy`` to 2.3e-7 m, and every ScanRefer val ``object_id`` in that scene has
  a row. ``_aligned_vert.npy`` (a 50k subsample) lies on the aligned vertices to 2.6e-7 m, but 2.9 m (median) from
  the raw ones.

So with ``aligned=True`` the evaluator gets ScanRefer-compatible GT boxes by taking the axis-aligned box, in
``world``, of the canonical points whose source vertices belong to the object (aggregation ``segments`` ->
``segIndices`` -> vertex rows -> canonical IDs via ``source_index``). With ``aligned=False`` the same recipe gives
LL3DA's unaligned ``_bbox.npy``. Note: an aligned box is *not* the transformed raw box (the rotation changes the
AABB); always recompute from points. The sidecar manifest records ``source_to_world`` and ``axis_alignment``.

GT files (segs, aggregation, labels PLY, the label map) are never opened here; their paths go into the sidecar
manifest for ``pcharness.eval``.
"""

from __future__ import annotations

import hashlib
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from pcharness.contracts import CoordinateContract
from pcharness.data.adapters import DatasetAdapter, register_adapter, sidecar_path, write_sidecar_manifest
from pcharness.data.roots import roots
from pcharness.data.s3dis import _save_npy_atomic
from pcharness.data.voxel import voxel_representatives
from pcharness.scene.loaded import LoadedScene

_SCENE_RE = re.compile(r"^scene[0-9]{4}_[0-9]{2}$")
_SPLIT_DIR = Path(__file__).resolve().parent / "meta"
SPLITS = ("train", "val", "test")

_PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
              "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
              "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def read_ply_vertices(path: str | os.PathLike) -> np.ndarray:
    """Read the ``vertex`` element of a PLY file as a numpy structured array, in file order.

    Fast path: binary PLY whose first element is ``vertex`` with scalar properties only (ScanNet's layout); the
    vertex block is read directly, without parsing faces. Anything else falls back to ``plyfile``.
    """
    path = Path(path)
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"{path}: not a PLY file")
        fmt, elements, cur = None, [], None
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: truncated PLY header")
            tok = line.decode("ascii", errors="replace").split()
            if not tok or tok[0] in ("comment", "obj_info"):
                continue
            if tok[0] == "end_header":
                break
            if tok[0] == "format":
                fmt = tok[1]
            elif tok[0] == "element":
                cur = [tok[1], int(tok[2]), []]
                elements.append(cur)
            elif tok[0] == "property" and cur is not None:
                cur[2].append(tok[1:])
        offset = f.tell()
    endian = {"binary_little_endian": "<", "binary_big_endian": ">"}.get(fmt or "")
    if (endian and elements and elements[0][0] == "vertex"
            and all(len(p) == 2 and p[0] in _PLY_TYPES for p in elements[0][2])):
        dtype = np.dtype([(p[1], endian + _PLY_TYPES[p[0]]) for p in elements[0][2]])
        n = elements[0][1]
        data = np.fromfile(path, dtype=dtype, count=n, offset=offset)
        if len(data) != n:
            raise ValueError(f"{path}: expected {n} vertices, file holds {len(data)}")
        return data
    from plyfile import PlyData  # slow path (parses every element)

    return np.asarray(PlyData.read(str(path))["vertex"].data)


def read_axis_alignment(meta_file: str | os.PathLike) -> np.ndarray | None:
    """The 4x4 ``axisAlignment`` matrix (row-major, float64) from a ScanNet ``<scene>.txt``, or None if absent."""
    with open(meta_file, encoding="utf-8") as f:
        for line in f:
            key, _, value = line.partition("=")
            if key.strip() == "axisAlignment":
                vals = [float(t) for t in value.split()]
                if len(vals) != 16:
                    raise ValueError(f"{meta_file}: axisAlignment needs 16 numbers, got {len(vals)}")
                m = np.array(vals, dtype=np.float64).reshape(4, 4)
                if not np.all(np.isfinite(m)):
                    raise ValueError(f"{meta_file}: non-finite axisAlignment")
                return m
    return None


def split_ids(split: str) -> list[str]:
    """Official ScanNet v2 scene IDs of ``split`` (``train`` 1201, ``val`` 312, ``test`` 100), sorted.

    Vendored from the ScanNet benchmark lists (``scannetv2_<split>.txt``) in ``pcharness/data/meta``. These are
    dataset metadata; benchmark subsets are split manifests.
    """
    if split not in SPLITS:
        raise ValueError(f"ScanNet split must be one of {SPLITS}, got {split!r}")
    text = (_SPLIT_DIR / f"scannetv2_{split}.txt").read_text(encoding="utf-8")
    return sorted({t for t in text.split() if _SCENE_RE.match(t)})


@register_adapter
class ScanNetAdapter(DatasetAdapter):
    """``load("scene0011_00", aligned=True, voxel_m=None, profile=None, sidecar_dir=None, write_sidecar=True)``.

    - Points: every ``_vh_clean_2.ply`` vertex; positions float64 (from float32) in metres, colours uint8, no
      normals (the mesh has none; segmentation computes its own).
    - ``aligned``: apply ``axisAlignment`` (default True; see the module docstring for the frame evidence).
      ``coord.source_to_world`` holds the applied matrix.
    - ``voxel_m``: optional deterministic voxel downsampling (metres; default None keeps every vertex), as in the
      S3DIS adapter; applied in ``world``. ``source_index`` maps canonical IDs to PLY vertex rows.
    - ``profile``: data profile for :func:`pcharness.data.roots`.
    - The sidecar manifest (``outputs/sidecars/scannet/...json``) records the GT file paths (segs, aggregation,
      labels PLY, label map), ``source_to_world``, ``axis_alignment``, a copy of ``source_index`` (``.npy``) and its
      sha256. ``LoadedScene.gt_sidecar_path`` points to it.
    """

    name = "scannet"
    version = "1"
    root_key = "scannet_scans"

    def list_scenes(self, profile: str | None = None, split: str | None = None) -> list[str]:
        """Sorted scene IDs that have a ``_vh_clean_2.ply`` under the root; ``split`` (``train``/``val``/``test``)
        keeps only the official split's scenes."""
        root = self.root(profile)
        found = sorted(p.parent.name for p in root.glob("scene*_*/scene*_*_vh_clean_2.ply")
                       if _SCENE_RE.match(p.parent.name) and p.name == f"{p.parent.name}_vh_clean_2.ply")
        if split is None:
            return found
        keep = set(split_ids(split))
        return [s for s in found if s in keep]

    def load(self, scene_id: str, *, aligned: bool = True, voxel_m: float | None = None, profile: str | None = None,
             sidecar_dir: str | os.PathLike | None = None, write_sidecar: bool = True, **opts: Any) -> LoadedScene:
        if opts:
            raise TypeError(f"unknown ScanNet load options {sorted(opts)}")
        if not isinstance(scene_id, str) or not _SCENE_RE.match(scene_id):
            raise ValueError(f"ScanNet scene_id must look like 'scene0011_00', got {scene_id!r}")
        r = roots(profile)
        d = r[self.root_key] / scene_id
        ply = d / f"{scene_id}_vh_clean_2.ply"
        if not ply.exists():
            raise FileNotFoundError(f"ScanNet scene not found: {ply} (profile {r.profile!r})")
        v = read_ply_vertices(ply)
        src = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
        rgb_all = np.stack([v["red"], v["green"], v["blue"]], axis=1).astype(np.uint8)
        n_source = len(src)
        meta_file = d / f"{scene_id}.txt"
        axis = read_axis_alignment(meta_file) if meta_file.exists() else None
        s2w = axis if (aligned and axis is not None) else np.eye(4)
        world = src @ s2w[:3, :3].T + s2w[:3, 3] if aligned and axis is not None else src
        if voxel_m:
            idx = voxel_representatives(world, float(voxel_m))
        else:
            idx = np.arange(n_source, dtype=np.int64)
        xyz, rgb = world[idx], rgb_all[idx]
        coord = CoordinateContract(source_to_world=tuple(tuple(float(x) for x in row) for row in s2w))
        axis_state = "absent" if axis is None else ("applied" if aligned else "not_applied")
        vtag = f"v{float(voxel_m):g}" if voxel_m else "full"
        gt_path = None
        if write_sidecar:
            tag = f"__{r.profile}__{'aligned' if aligned else 'raw'}__{vtag}"
            manifest_dir = Path(sidecar_dir) if sidecar_dir is not None else None
            base = sidecar_path(self.name, scene_id, manifest_dir, tag)
            si_path = base.with_name(base.stem + "_source_index.npy")
            _save_npy_atomic(si_path, idx)
            gt_candidates = {
                "segs": d / f"{scene_id}_vh_clean_2.0.010000.segs.json",
                "aggregation": d / f"{scene_id}.aggregation.json",
                "labels_ply": d / f"{scene_id}_vh_clean_2.labels.ply",
            }
            label_map = r.get("scannet_labelmap")
            manifest = {
                "format": "pch-gt-sidecar/1", "adapter": self.name, "adapter_version": self.version,
                "scene_id": scene_id, "profile": r.profile, "voxel_m": float(voxel_m) if voxel_m else None,
                "n_points": int(len(idx)), "n_source": int(n_source),
                "gt_files": {k: str(p) for k, p in gt_candidates.items() if p.exists()},
                "label_map": str(label_map) if label_map is not None and label_map.exists() else None,
                "points_file": str(ply), "meta_file": str(meta_file) if meta_file.exists() else None,
                "aligned": bool(aligned), "axis_alignment_state": axis_state,
                "axis_alignment": axis.tolist() if axis is not None else None,
                "source_to_world": s2w.tolist(),
                "box_frame": ("world: GT boxes are axis-aligned boxes of the object's points in world (aggregation "
                              "objectId -> segments -> segIndices -> vertex rows -> canonical IDs via "
                              "source_index). aligned=True reproduces ScanRefer/LL3DA _aligned_bbox.npy."),
                "source_index": str(si_path),
                "source_index_sha256": hashlib.sha256(np.ascontiguousarray(idx, dtype="<i8").tobytes()).hexdigest(),
            }
            gt_path = str(write_sidecar_manifest(self.name, scene_id, manifest, manifest_dir, tag))
        return LoadedScene(
            xyz=xyz, rgb=rgb, normals=None, coord=coord, source_index=idx,
            scene_id=f"{self.name}:{scene_id}", adapter=self.name, adapter_version=self.version,
            gt_sidecar_path=gt_path,
            meta={"aligned": bool(aligned), "axis_alignment": axis_state,
                  "voxel_m": float(voxel_m) if voxel_m else None, "n_source": int(n_source), "profile": r.profile},
        )


# ---------------------------------------------------------------------------------------------- neutral scene ids
#: Salt of the neutral scene id hash (fixed: changing it renames every neutral scene).
NEUTRAL_SALT = "pch-scannet-neutral-v1|"
NEUTRAL_RE = re.compile(r"^scene-[0-9a-f]{10}$")


def neutral_scene_id(scan: str) -> str:
    """The neutral id ``scene-<sha256(salt|scan)[:10]>`` of a ScanNet scan id (``scene0011_00``)."""
    if not isinstance(scan, str) or not _SCENE_RE.match(scan):
        raise ValueError(f"ScanNet scene_id must look like 'scene0011_00', got {scan!r}")
    return "scene-" + hashlib.sha256((NEUTRAL_SALT + scan).encode()).hexdigest()[:10]


@lru_cache(maxsize=1)
def _neutral_index() -> dict[str, str]:
    """``{neutral id: scan}`` over every official ScanNet v2 scan (the vendored train/val/test lists)."""
    out: dict[str, str] = {}
    for split in SPLITS:
        for scan in split_ids(split):
            nid = neutral_scene_id(scan)
            if out.setdefault(nid, scan) != scan:  # pragma: no cover  (40-bit prefix; none among the 1613 scans)
                raise ValueError(f"neutral id collision: {out[nid]} / {scan}")
    return out


def scan_of_neutral(scene_id: str) -> str:
    """The ScanNet scan id behind a neutral id (KeyError if it names no official scan). Never give the result to an
    agent: it is for loading the scene and for evaluator code."""
    if not isinstance(scene_id, str) or not NEUTRAL_RE.match(scene_id):
        raise ValueError(f"neutral scene id must look like 'scene-0123456789', got {scene_id!r}")
    try:
        return _neutral_index()[scene_id]
    except KeyError:
        raise KeyError(f"{scene_id!r} is not the neutral id of an official ScanNet v2 scan") from None


@register_adapter
class NeutralScanNetAdapter(DatasetAdapter):
    """ScanNet v2 scans under neutral ids: ``load("scene-0123456789", profile=None)``.

    The scene is exactly :class:`ScanNetAdapter`'s ``load(scan, aligned=True, voxel_m=None)`` (every
    ``_vh_clean_2.ply`` vertex in file order, axis-aligned ``world``), so point indices are PLY vertex rows and a
    Mask3D cache entry computed for the ``scannet`` load of the same scan is found (the cache key is the xyz
    fingerprint). Only the identity changes: ``scene_id = "scannet_neutral:scene-<10 hex>"`` and no GT sidecar, so
    nothing an agent sees names the scan. Benchmark tasks use this adapter. Neutral ids are a salted hash of the scan
    id (:func:`neutral_scene_id`), resolved here against the vendored official scan lists.
    """

    name = "scannet_neutral"
    version = "1"
    root_key = "scannet_scans"

    def list_scenes(self, profile: str | None = None, split: str | None = None) -> list[str]:
        """Sorted neutral ids of the ScanNet scans present under the root (optionally of one official split)."""
        return sorted(neutral_scene_id(s) for s in ScanNetAdapter().list_scenes(profile, split))

    def load(self, scene_id: str, *, profile: str | None = None, voxel_m: float | None = None,
             **opts: Any) -> LoadedScene:
        if opts:
            raise TypeError(f"unknown {self.name} load options {sorted(opts)}")
        if voxel_m:
            raise ValueError(f"{self.name} keeps every vertex (point index = PLY vertex row); voxel_m is not supported")
        s = ScanNetAdapter().load(scan_of_neutral(scene_id), aligned=True, voxel_m=None, profile=profile,
                                  write_sidecar=False)
        return LoadedScene(xyz=s.xyz, rgb=s.rgb, normals=None, coord=s.coord, source_index=s.source_index,
                           scene_id=f"{self.name}:{scene_id}", adapter=self.name, adapter_version=self.version,
                           gt_sidecar_path=None, meta=dict(s.meta))
