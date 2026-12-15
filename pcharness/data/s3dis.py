"""S3DIS adapter (Pointcept ``.npy`` rooms).

Layout under ``roots()["s3dis"]``: ``Area_k/<room>/{coord,color,normal,segment,instance}.npy``. Units are metres and
the frame is already +Z up, so ``source_to_world`` is the identity (no centring or normalisation): GT and the agent
share the frame. ``segment.npy``/``instance.npy`` are **not** loaded; their paths go into the sidecar manifest.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from pcharness.contracts import CoordinateContract
from pcharness.data.adapters import (DatasetAdapter, atomic_save_npy, register_adapter, sidecar_path,
                                     write_sidecar_manifest)
from pcharness.data.roots import roots
from pcharness.data.voxel import voxel_representatives
from pcharness.scene.loaded import LoadedScene

_SCENE_RE = re.compile(r"^Area_[1-6]/[A-Za-z]+_[0-9]+$")


def _save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    """:func:`~pcharness.data.adapters.atomic_save_npy`, skipped when an equal array is already stored."""
    if path.exists():
        try:
            if np.array_equal(np.load(path, allow_pickle=False), arr):
                return
        except (OSError, ValueError):
            pass
    atomic_save_npy(path, arr)


@register_adapter
class S3DISAdapter(DatasetAdapter):
    """``load("Area_5/office_19", voxel_m=0.02, profile=None, sidecar_dir=None, write_sidecar=True)``.

    - ``voxel_m``: deterministic voxel downsampling (metres; default 0.02; None or 0 keeps every point). The
      representative of a voxel is the point nearest its centre, ties to the smallest original index
      (:func:`pcharness.data.voxel.voxel_representatives`); ``source_index`` maps canonical IDs to those rows.
    - ``profile``: data profile for :func:`pcharness.data.roots`.
    - Positions are float64 (from float32 files), colours uint8, normals float32.
    - The sidecar manifest (``outputs/sidecars/s3dis/...json``) records the GT file paths, a copy of
      ``source_index`` (``.npy``) and its sha256. ``LoadedScene.gt_sidecar_path`` points to it.
    """

    name = "s3dis"
    version = "1"
    root_key = "s3dis"

    def list_scenes(self, profile: str | None = None, split: str | None = None) -> list[str]:
        """``Area_k/<room>`` IDs that have a ``coord.npy`` under the root; ``split`` (``Area_1`` ... ``Area_6``, the
        dataset's own area directories) keeps one area."""
        if split is not None and not re.fullmatch(r"Area_[1-6]", str(split)):
            raise ValueError(f"S3DIS split must be an area 'Area_1' ... 'Area_6', got {split!r}")
        root = self.root(profile)
        return sorted(f"{p.parent.parent.name}/{p.parent.name}" for p in root.glob(f"{split or 'Area_*'}/*/coord.npy")
                      if _SCENE_RE.match(f"{p.parent.parent.name}/{p.parent.name}"))

    def load(self, scene_id: str, *, voxel_m: float | None = 0.02, profile: str | None = None,
             sidecar_dir: str | os.PathLike | None = None, write_sidecar: bool = True, **opts: Any) -> LoadedScene:
        if opts:
            raise TypeError(f"unknown S3DIS load options {sorted(opts)}")
        if not isinstance(scene_id, str) or not _SCENE_RE.match(scene_id):
            raise ValueError(f"S3DIS scene_id must look like 'Area_5/office_19', got {scene_id!r}")
        r = roots(profile)
        room = r[self.root_key] / scene_id
        if not (room / "coord.npy").exists():
            raise FileNotFoundError(f"S3DIS room not found: {room} (profile {r.profile!r})")
        coord = np.load(room / "coord.npy", allow_pickle=False).astype(np.float64)
        n_source = len(coord)
        if voxel_m:
            idx = voxel_representatives(coord, float(voxel_m))
        else:
            idx = np.arange(n_source, dtype=np.int64)
        xyz = coord[idx]
        rgb = np.load(room / "color.npy", allow_pickle=False)[idx]
        if rgb.dtype != np.uint8:
            rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
        normals = np.load(room / "normal.npy", mmap_mode="r")[idx] if (room / "normal.npy").exists() else None
        vtag = f"v{float(voxel_m):g}" if voxel_m else "full"
        gt_path = None
        if write_sidecar:
            tag = f"__{r.profile}__{vtag}"
            manifest_dir = Path(sidecar_dir) if sidecar_dir is not None else None
            base = sidecar_path(self.name, scene_id, manifest_dir, tag)
            si_path = base.with_name(base.stem + "_source_index.npy")
            _save_npy_atomic(si_path, idx)
            manifest = {
                "format": "pch-gt-sidecar/1", "adapter": self.name, "adapter_version": self.version,
                "scene_id": scene_id, "profile": r.profile, "voxel_m": float(voxel_m) if voxel_m else None,
                "n_points": int(len(idx)), "n_source": int(n_source),
                "gt_files": {k: str(room / f"{k}.npy") for k in ("segment", "instance")
                             if (room / f"{k}.npy").exists()},
                "source_index": str(si_path),
                "source_index_sha256": hashlib.sha256(np.ascontiguousarray(idx, dtype="<i8").tobytes()).hexdigest(),
            }
            gt_path = str(write_sidecar_manifest(self.name, scene_id, manifest, manifest_dir, tag))
        return LoadedScene(
            xyz=xyz, rgb=rgb, normals=normals, coord=CoordinateContract(), source_index=idx,
            scene_id=f"{self.name}:{scene_id}", adapter=self.name, adapter_version=self.version,
            gt_sidecar_path=gt_path,
            meta={"voxel_m": float(voxel_m) if voxel_m else None, "n_source": int(n_source), "profile": r.profile},
        )
