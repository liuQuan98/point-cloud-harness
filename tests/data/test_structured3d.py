"""Structured3D adapter: metric room extents, +Z up, identity frame, determinism across processes, sidecar manifest, GT
isolation, listing."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
from _gt_isolation import assert_no_gt_reachable

from pcharness.data import get_adapter, load_scene, roots
from pcharness.data.roots import REPO_ROOT
from pcharness.scene import SceneStore

SCENE = "val/scene_03000/room_171"


def _available() -> bool:
    try:
        return (roots()["structured3d"] / SCENE / "coord.npy").exists()
    except (KeyError, ValueError):
        return False


needs_any = pytest.mark.skipif(not _available(), reason="no Structured3D data in the active data profile")


def _profile() -> str:
    return roots().profile


_CODE = """
import sys, time
from pcharness.data import load_scene
from pcharness.scene import SceneStore
t = time.perf_counter()
s = load_scene("structured3d", "val/scene_03000/room_171", profile=sys.argv[1], sidecar_dir=sys.argv[2])
fp = SceneStore(s).state.geometry_fingerprint
print(fp, s.n_points, time.perf_counter() - t)
"""


@needs_any
def test_deterministic_across_processes(run_dir):
    outs = []
    for _ in range(2):
        p = subprocess.run([sys.executable, "-c", _CODE, _profile(), str(run_dir)], cwd=REPO_ROOT,
                           capture_output=True, text=True, check=True)
        fp, n, secs = p.stdout.split()
        outs.append((fp, int(n)))
        assert float(secs) < 10.0
    assert outs[0] == outs[1] and len(outs[0][0]) == 64




@needs_any
def test_metric_extents_up_axis_and_frame(run_dir):
    s = load_scene("structured3d", SCENE, profile=_profile(), sidecar_dir=run_dir)
    room = roots(_profile())["structured3d"] / SCENE
    src = np.load(room / "coord.npy", mmap_mode="r")
    assert s.scene_id == f"structured3d:{SCENE}" and s.adapter == "structured3d"
    assert s.n_points == len(src) and np.array_equal(s.source_index, np.arange(len(src)))
    assert s.xyz.dtype == np.float64 and s.rgb.dtype == np.uint8 and s.normals.dtype == np.float32
    # world == file frame (already metres, +Z up): no centring, no scaling
    assert np.array_equal(s.xyz, np.asarray(src, dtype=np.float64))
    assert s.coord.source_to_world_matrix().tolist() == np.eye(4).tolist()
    ext = s.xyz.max(0) - s.xyz.min(0)
    assert 2.0 <= ext[:2].max() <= 15.0 and ext[:2].min() >= 1.0  # metric room footprint
    assert 2.0 <= ext[2] <= 4.0  # room height: Z is vertical
    z = s.xyz[:, 2]
    assert abs(np.percentile(z, 1)) < 0.05  # floor at z = 0
    lo = z < np.percentile(z, 2)
    assert np.mean(np.abs(s.normals[lo, 2])) > 0.9  # floor normals point along Z
    assert_no_gt_reachable(s)


@needs_any
def test_sidecar_voxel_bad_ids_and_listing(run_dir):
    s = load_scene("structured3d", SCENE, profile=_profile(), sidecar_dir=run_dir)
    m = json.loads(open(s.gt_sidecar_path).read())
    assert m["format"] == "pch-gt-sidecar/1" and m["adapter"] == "structured3d" and m["scene_id"] == SCENE
    assert m["gt_files"]["segment"].endswith(f"{SCENE}/segment.npy")
    assert set(m["gt_files"]) <= {"segment", "instance"}
    assert m["source_to_world"] == np.eye(4).tolist() and m["voxel_m"] is None
    assert np.array_equal(np.load(m["source_index"]), s.source_index)

    v = load_scene("structured3d", SCENE, voxel_m=0.02, profile=_profile(), sidecar_dir=run_dir)
    assert v.n_points < s.n_points and np.array_equal(v.xyz, s.xyz[v.source_index])
    assert len(np.unique(np.floor(v.xyz / 0.02).astype(np.int64), axis=0)) == v.n_points
    assert v.gt_sidecar_path != s.gt_sidecar_path

    for bad in ("../val/scene_03000/room_171", "scene_03000/room_171", "dev/scene_03000/room_171",
                "val/scene_03000/room_171/..", "val/scene_3000/room_171"):
        with pytest.raises(ValueError):
            load_scene("structured3d", bad, profile=_profile())
    with pytest.raises(FileNotFoundError):
        load_scene("structured3d", "val/scene_03000/room_999999", profile=_profile())
    with pytest.raises(TypeError):
        load_scene("structured3d", SCENE, profile=_profile(), bogus=1)

    a = get_adapter("structured3d")
    val = a.list_scenes(_profile(), split="val")
    assert SCENE in val and val == sorted(val) and all(x.startswith("val/") for x in val)
    assert SCENE in a.list_scenes(_profile()) and SCENE not in a.list_scenes(_profile(), split="train")
    with pytest.raises(ValueError):
        a.list_scenes(_profile(), split="dev")
