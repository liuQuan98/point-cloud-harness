"""The ``scannet_neutral`` adapter: neutral ids, and scenes identical to the ``scannet`` aligned, unvoxelised load."""

from __future__ import annotations

import re

import numpy as np
import pytest

from pcharness.data import get_adapter, list_adapters, load_scene
from pcharness.data.scannet import neutral_scene_id, scan_of_neutral, split_ids
from pcharness.segment import mask3d

ROT90 = [[0.0, -1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 2.0], [0.0, 0.0, 1.0, -0.5], [0.0, 0.0, 0.0, 1.0]]


def _write_scan(root, scan: str, n: int = 50) -> None:
    rng = np.random.default_rng(0)
    d = root / scan
    d.mkdir(parents=True)
    head = (f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\nproperty float x\nproperty float y\n"
            "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n"
            "element face 0\nproperty list uchar int vertex_indices\nend_header\n").encode()
    v = np.zeros(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    for k in ("x", "y", "z"):
        v[k] = rng.uniform(-2, 2, n)
    for k in ("r", "g", "b"):
        v[k] = rng.integers(0, 256, n)
    (d / f"{scan}_vh_clean_2.ply").write_bytes(head + v.tobytes())
    (d / f"{scan}.txt").write_text("axisAlignment = " + " ".join(str(x) for r in ROT90 for x in r) + "\n")


@pytest.fixture
def scans(run_dir, monkeypatch):
    root = run_dir / "scans"
    for s in ("scene0011_00", "scene0707_00"):
        _write_scan(root, s)
    local = run_dir / "data.local.yaml"
    local.write_text(f"profile: t\nt:\n  scannet_scans: {root.as_posix()}\n")
    monkeypatch.setenv("PCH_DATA_LOCAL", str(local))
    monkeypatch.delenv("PCH_DATA_PROFILE", raising=False)
    return root


def test_neutral_ids():
    nid = neutral_scene_id("scene0011_00")
    assert re.fullmatch(r"scene-[0-9a-f]{10}", nid) and scan_of_neutral(nid) == "scene0011_00"
    every = [s for sp in ("train", "val", "test") for s in split_ids(sp)]
    assert len({neutral_scene_id(s) for s in every}) == len(every) == 1613
    with pytest.raises(ValueError):
        neutral_scene_id("scene_0001")
    with pytest.raises(ValueError):
        scan_of_neutral("scene0011_00")
    with pytest.raises(KeyError):
        scan_of_neutral("scene-0000000000")


def test_load_equals_scannet_aligned(scans):
    assert "scannet_neutral" in list_adapters()
    nid = neutral_scene_id("scene0011_00")
    s = load_scene("scannet_neutral", nid)
    r = load_scene("scannet", "scene0011_00", write_sidecar=False)
    assert np.array_equal(s.xyz, r.xyz) and np.array_equal(s.rgb, r.rgb)
    assert np.array_equal(s.source_index, np.arange(50)) and s.coord == r.coord
    assert s.scene_id == f"scannet_neutral:{nid}" and s.adapter == "scannet_neutral"
    assert s.gt_sidecar_path is None and s.normals is None
    assert "scene0011" not in repr(s.meta) and "scene0011" not in s.scene_id
    assert mask3d.plain_fingerprint(s) == mask3d.plain_fingerprint(r)  # the Mask3D cache key is shared
    assert mask3d.checkpoint_for(s) == mask3d.checkpoint_for(r) == "scannet200_val"
    assert get_adapter("scannet_neutral").list_scenes() == sorted([nid, neutral_scene_id("scene0707_00")])
    assert get_adapter("scannet_neutral").list_scenes(split="test") == [neutral_scene_id("scene0707_00")]
    with pytest.raises(ValueError):
        load_scene("scannet_neutral", nid, voxel_m=0.05)
    with pytest.raises(TypeError):
        load_scene("scannet_neutral", nid, aligned=False)
