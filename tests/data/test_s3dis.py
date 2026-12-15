"""S3DIS adapter on Area_5/office_19: determinism across processes, speed, sidecar, frame."""

from __future__ import annotations

import json
import subprocess
import sys
import time

import numpy as np
import pytest

from pcharness.data import get_adapter, load_scene, roots
from pcharness.data.roots import REPO_ROOT
from pcharness.scene import SceneStore

SCENE = "Area_5/office_19"


def _available() -> bool:
    try:
        return (roots()["s3dis"] / SCENE / "coord.npy").exists()
    except (KeyError, ValueError):
        return False


needs_any = pytest.mark.skipif(not _available(), reason="no S3DIS data in the active data profile")


def _profile() -> str:
    return roots().profile


_CODE = """
import sys, time
from pcharness.data import load_scene
from pcharness.scene import SceneStore
t = time.perf_counter()
s = load_scene("s3dis", "Area_5/office_19", voxel_m=0.02, profile=sys.argv[1], sidecar_dir=sys.argv[2])
fp = SceneStore(s).state.geometry_fingerprint
print(fp, s.n_points, time.perf_counter() - t)
"""


@needs_any
def test_office19_deterministic_across_processes_and_fast(run_dir):
    outs = []
    for _ in range(2):
        p = subprocess.run([sys.executable, "-c", _CODE, _profile(), str(run_dir)], cwd=REPO_ROOT,
                           capture_output=True, text=True, check=True)
        fp, n, secs = p.stdout.split()
        outs.append((fp, int(n)))
        assert float(secs) < 10.0
    assert outs[0] == outs[1] and len(outs[0][0]) == 64
    assert 100_000 < outs[0][1] < 1_641_506




@needs_any
def test_office19_contents_frame_and_sidecar(run_dir):
    s = load_scene("s3dis", SCENE, voxel_m=0.02, profile=_profile(), sidecar_dir=run_dir)
    room = roots(_profile())["s3dis"] / SCENE
    src = np.load(room / "coord.npy", mmap_mode="r")
    assert s.scene_id == "s3dis:Area_5/office_19" and s.adapter == "s3dis"
    assert s.xyz.dtype == np.float64 and s.rgb.dtype == np.uint8 and s.normals.dtype == np.float32
    # world == dataset frame: positions are the source rows, not centred or normalised
    assert np.array_equal(s.xyz, np.asarray(src[s.source_index], dtype=np.float64))
    assert s.coord.source_to_world_matrix().tolist() == np.eye(4).tolist()
    assert np.array_equal(s.rgb, np.load(room / "color.npy", mmap_mode="r")[s.source_index])
    # at most one point per 2 cm voxel
    cells = np.floor(s.xyz / 0.02).astype(np.int64)
    assert len(np.unique(cells, axis=0)) == s.n_points
    m = json.loads(open(s.gt_sidecar_path).read())
    assert m["gt_files"]["segment"].endswith("Area_5/office_19/segment.npy")
    assert m["gt_files"]["instance"].endswith("Area_5/office_19/instance.npy")
    assert np.array_equal(np.load(m["source_index"]), s.source_index)
    assert m["n_points"] == s.n_points and m["n_source"] == len(src) and m["voxel_m"] == 0.02
    assert not hasattr(s, "segment") and not hasattr(s, "instance")


@needs_any
def test_full_resolution_and_bad_ids(run_dir):
    full = load_scene("s3dis", SCENE, voxel_m=None, profile=_profile(), sidecar_dir=run_dir)
    assert full.n_points == full.meta["n_source"] and np.array_equal(full.source_index, np.arange(full.n_points))
    for bad in ("../Area_5/office_19", "Area_5/office_19/..", "Area_9/office_1", "office_19"):
        with pytest.raises(ValueError):
            load_scene("s3dis", bad, profile=_profile())
    with pytest.raises(TypeError):
        load_scene("s3dis", SCENE, profile=_profile(), bogus=1)
    assert SCENE in get_adapter("s3dis").list_scenes(_profile())
