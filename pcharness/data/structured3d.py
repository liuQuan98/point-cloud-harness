"""Structured3D adapter (Pointcept ``.npy`` rooms).

Layout under ``roots()["structured3d"]``: ``{train,val,test}/scene_xxxxx/room_yyy/{coord,color,normal,segment}.npy``
(``instance.npy`` is recorded too if a copy has it). Scene IDs are
``"<split>/scene_xxxxx/room_yyy"``, e.g. ``"val/scene_03000/room_171"``.

Frame decision: the Pointcept files are already **metres and +Z up**, so ``source_to_world`` is the identity and GT
(per-point ``segment.npy``, same rows) shares the frame. Evidence:

- Pointcept's ``preprocess_structured3d.py`` divides the original millimetre depths and camera positions by 1000
  and ends with a y<->z swap that makes Z vertical.
- On 13 val rooms (room_171 plus 12 random ones): the 1st z-percentile is 0.000-0.006 m (floor at z=0), the 99th is
  2.4-2.8 m (ceiling height), horizontal extents are 1.7-9.4 m, and points in the lowest and highest 2 % of z have
  ``|normal_z|`` near 1 (floor and ceiling planes). In millimetres or with Y up none of this would hold.

Caveat for evaluators with annotations in the *original* Structured3D frame (``annotation_3d.json``, mm, Z up):
reading Pointcept's code, its camera translations map original ``(x, y, z)`` to ``(y, x, z) / 1000``, an x<->y swap
(a reflection, det -1). The original release is not on this machine, so whether the fused cloud is mirrored relative
to the original layout was not verified. The benchmark GT used here is per-point, so it is unaffected.

GT files are never opened here; their paths go into the sidecar manifest for ``pcharness.eval``.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from pcharness.contracts import CoordinateContract
from pcharness.data.adapters import DatasetAdapter, register_adapter, sidecar_path, write_sidecar_manifest
from pcharness.data.roots import roots
from pcharness.data.s3dis import _save_npy_atomic
from pcharness.data.voxel import voxel_representatives
from pcharness.scene.loaded import LoadedScene

SPLITS = ("train", "val", "test")
_SCENE_RE = re.compile(r"^(train|val|test)/scene_[0-9]{5}/room_[0-9]+$")


@register_adapter
class Structured3DAdapter(DatasetAdapter):
    """``load("val/scene_03000/room_171", voxel_m=None, profile=None, sidecar_dir=None, write_sidecar=True)``.

    - Positions float64 (from float32 files) in metres, ``world`` = file frame (identity ``source_to_world``);
      colours uint8; normals float32.
    - ``voxel_m``: optional deterministic voxel downsampling (metres; default None keeps every point), as in the
      S3DIS adapter. ``source_index`` maps canonical IDs to file rows.
    - ``profile``: data profile for :func:`pcharness.data.roots`.
    - The sidecar manifest (``outputs/sidecars/structured3d/...json``) records the ``segment``/``instance`` paths
      that exist, a copy of ``source_index`` (``.npy``) and its sha256. ``LoadedScene.gt_sidecar_path`` points to it.
    """

    name = "structured3d"
    version = "1"
    root_key = "structured3d"

    def list_scenes(self, profile: str | None = None, split: str | None = None) -> list[str]:
        """Sorted ``<split>/scene_xxxxx/room_yyy`` IDs that have a ``coord.npy``; ``split`` restricts to one of
        ``train``/``val``/``test`` (the dataset's own directories)."""
        if split is not None and split not in SPLITS:
            raise ValueError(f"Structured3D split must be one of {SPLITS}, got {split!r}")
        root = self.root(profile)
        ids = ("/".join(p.parts[-4:-1]) for p in root.glob(f"{split or '*'}/scene_*/room_*/coord.npy"))
        return sorted(i for i in ids if _SCENE_RE.match(i))

    def load(self, scene_id: str, *, voxel_m: float | None = None, profile: str | None = None,
             sidecar_dir: str | os.PathLike | None = None, write_sidecar: bool = True, **opts: Any) -> LoadedScene:
        if opts:
            raise TypeError(f"unknown Structured3D load options {sorted(opts)}")
        if not isinstance(scene_id, str) or not _SCENE_RE.match(scene_id):
            raise ValueError(f"Structured3D scene_id must look like 'val/scene_03000/room_171', got {scene_id!r}")
        r = roots(profile)
        room = r[self.root_key] / scene_id
        if not (room / "coord.npy").exists():
            raise FileNotFoundError(f"Structured3D room not found: {room} (profile {r.profile!r})")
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
                "source_to_world": np.eye(4).tolist(),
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
