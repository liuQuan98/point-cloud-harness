"""ScanNet v2 adapter: vertex count, aligned frame, floor height, determinism across processes,
sidecar manifest, GT isolation, splits, PLY reader. Scene tests skip when no ScanNet root is available; the
synthetic-scene tests always run."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
from _gt_isolation import assert_no_gt_reachable

from pcharness.data import DataRoots, get_adapter, load_scene, roots
from pcharness.data import scannet as scannet_mod
from pcharness.data.roots import REPO_ROOT
from pcharness.data.scannet import read_axis_alignment, read_ply_vertices, split_ids
from pcharness.scene import SceneStore

SCENE = "scene0011_00"


def _available() -> bool:
    try:
        return (roots()["scannet_scans"] / SCENE / f"{SCENE}_vh_clean_2.ply").exists()
    except (KeyError, ValueError):
        return False


needs_any = pytest.mark.skipif(not _available(), reason="no ScanNet data in the active data profile")


def _profile() -> str:
    return roots().profile


def _scene_dir():
    return roots(_profile())["scannet_scans"] / SCENE


def _ply_header_count(path) -> int:
    with open(path, "rb") as f:
        for line in f:
            if line.startswith(b"element vertex"):
                return int(line.split()[2])
            if line.startswith(b"end_header"):
                break
    raise AssertionError("no vertex element")


_CODE = """
import sys, time
from pcharness.data import load_scene
from pcharness.scene import SceneStore
t = time.perf_counter()
s = load_scene("scannet", "scene0011_00", profile=sys.argv[1], sidecar_dir=sys.argv[2])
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
def test_all_vertices_aligned_frame_and_floor(run_dir):
    s = load_scene("scannet", SCENE, profile=_profile(), sidecar_dir=run_dir)
    d = _scene_dir()
    ply = d / f"{SCENE}_vh_clean_2.ply"
    assert s.scene_id == "scannet:scene0011_00" and s.adapter == "scannet"
    # every vertex, in file order
    assert s.n_points == _ply_header_count(ply) == 237360
    assert np.array_equal(s.source_index, np.arange(s.n_points))
    assert s.xyz.dtype == np.float64 and s.rgb.dtype == np.uint8 and s.normals is None
    # world = axisAlignment @ PLY vertex (independent reader: plyfile)
    from plyfile import PlyData
    v = PlyData.read(str(ply))["vertex"].data
    raw = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    a = read_axis_alignment(d / f"{SCENE}.txt")
    assert a is not None and np.allclose(a[3], [0, 0, 0, 1]) and np.allclose(a[2, :3], [0, 0, 1])  # yaw only
    assert np.array_equal(s.coord.source_to_world_matrix(), a)
    assert np.allclose(s.xyz, raw @ a[:3, :3].T + a[:3, 3], atol=1e-9)
    assert np.array_equal(s.rgb, np.stack([v["red"], v["green"], v["blue"]], 1))
    assert s.meta["aligned"] is True and s.meta["axis_alignment"] == "applied"
    # metres, +Z up: floor percentile near 0, room height and footprint plausible
    z = s.xyz[:, 2]
    assert abs(np.percentile(z, 2)) < 0.1 and abs(np.percentile(z, 1)) < 0.1
    ext = s.xyz.max(0) - s.xyz.min(0)
    assert 2.0 < ext[2] < 4.0 and 2.0 < ext[:2].max() < 15.0
    assert_no_gt_reachable(s)


@needs_any
def test_unaligned_option_keeps_raw_frame(run_dir):
    s = load_scene("scannet", SCENE, aligned=False, profile=_profile(), sidecar_dir=run_dir)
    raw = read_ply_vertices(_scene_dir() / f"{SCENE}_vh_clean_2.ply")
    assert np.array_equal(s.xyz, np.stack([raw["x"], raw["y"], raw["z"]], 1).astype(np.float64))
    assert s.coord.source_to_world_matrix().tolist() == np.eye(4).tolist()
    assert s.meta["axis_alignment"] == "not_applied"
    m = json.loads(open(s.gt_sidecar_path).read())
    assert m["aligned"] is False and m["source_to_world"] == np.eye(4).tolist() and m["axis_alignment"] is not None


@needs_any
def test_sidecar_manifest_has_gt_paths_only(run_dir):
    s = load_scene("scannet", SCENE, profile=_profile(), sidecar_dir=run_dir)
    m = json.loads(open(s.gt_sidecar_path).read())
    assert m["format"] == "pch-gt-sidecar/1" and m["adapter"] == "scannet" and m["scene_id"] == SCENE
    assert m["gt_files"]["segs"].endswith(f"{SCENE}/{SCENE}_vh_clean_2.0.010000.segs.json")
    assert m["gt_files"]["aggregation"].endswith(f"{SCENE}/{SCENE}.aggregation.json")
    assert m["gt_files"]["labels_ply"].endswith(f"{SCENE}/{SCENE}_vh_clean_2.labels.ply")
    assert m["label_map"].endswith("scannetv2-labels.combined.tsv")
    assert m["aligned"] is True and m["axis_alignment_state"] == "applied"
    assert m["source_to_world"] == s.coord.source_to_world_matrix().tolist() == m["axis_alignment"]
    assert np.array_equal(np.load(m["source_index"]), s.source_index)
    assert m["n_points"] == m["n_source"] == s.n_points and m["voxel_m"] is None
    # the manifest holds paths and small metadata, never label arrays
    assert len(json.dumps(m)) < 5000


@needs_any
def test_voxel_option_bad_ids_and_listing(run_dir):
    s = load_scene("scannet", SCENE, voxel_m=0.05, profile=_profile(), sidecar_dir=run_dir)
    full = load_scene("scannet", SCENE, profile=_profile(), sidecar_dir=run_dir)
    assert s.n_points < full.n_points and s.meta["n_source"] == full.n_points
    assert np.array_equal(s.xyz, full.xyz[s.source_index])
    assert len(np.unique(np.floor(s.xyz / 0.05).astype(np.int64), axis=0)) == s.n_points
    assert s.gt_sidecar_path != full.gt_sidecar_path
    for bad in ("../scene0011_00", "scene0011_00/..", "scene11_00", "scene0011_00_vh_clean_2"):
        with pytest.raises(ValueError):
            load_scene("scannet", bad, profile=_profile())
    with pytest.raises(FileNotFoundError):
        load_scene("scannet", "scene9999_99", profile=_profile())
    with pytest.raises(TypeError):
        load_scene("scannet", SCENE, profile=_profile(), bogus=1)
    a = get_adapter("scannet")
    listed = a.list_scenes(_profile())
    assert SCENE in listed and listed == sorted(listed)
    assert SCENE in a.list_scenes(_profile(), split="val") and SCENE not in a.list_scenes(_profile(), split="train")


def test_official_splits_vendored():
    tr, va, te = split_ids("train"), split_ids("val"), split_ids("test")
    assert (len(tr), len(va), len(te)) == (1201, 312, 100)
    assert not (set(tr) & set(va)) and not (set(te) & (set(tr) | set(va)))
    assert SCENE in va and tr == sorted(tr)
    with pytest.raises(ValueError):
        split_ids("dev")


# --- synthetic scene (always runs): PLY reader paths, missing axisAlignment, adapter plumbing ---------------------

def _write_ply(path, xyz, rgb, ascii_fmt=False, with_faces=True):
    n = len(xyz)
    head = ["ply", f"format {'ascii' if ascii_fmt else 'binary_little_endian'} 1.0", "comment test",
            f"element vertex {n}", "property float x", "property float y", "property float z",
            "property uchar red", "property uchar green", "property uchar blue", "property uchar alpha"]
    if with_faces:
        head += ["element face 1", "property list uchar int vertex_indices"]
    head += ["end_header"]
    with open(path, "wb") as f:
        f.write(("\n".join(head) + "\n").encode())
        if ascii_fmt:
            for p, c in zip(xyz, rgb):
                f.write(f"{p[0]} {p[1]} {p[2]} {c[0]} {c[1]} {c[2]} 255\n".encode())
            if with_faces:
                f.write(b"3 0 1 2\n")
        else:
            dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"),
                           ("blue", "u1"), ("alpha", "u1")])
            rec = np.zeros(n, dtype=dt)
            rec["x"], rec["y"], rec["z"] = xyz.T
            rec["red"], rec["green"], rec["blue"], rec["alpha"] = *rgb.T, 255
            f.write(rec.tobytes())
            if with_faces:
                f.write(np.uint8(3).tobytes() + np.array([0, 1, 2], "<i4").tobytes())


def _fake_scene(run_dir, axis_line: str | None):
    rng = np.random.default_rng(0)
    xyz = rng.uniform(-2, 2, (500, 3)).astype(np.float32)
    rgb = rng.integers(0, 256, (500, 3), dtype=np.uint8)
    d = run_dir / "scans" / "scene0999_00"
    d.mkdir(parents=True)
    _write_ply(d / "scene0999_00_vh_clean_2.ply", xyz, rgb)
    (d / "scene0999_00.txt").write_text((axis_line + "\n" if axis_line else "") + "sceneType = Test\n")
    return xyz, rgb


@pytest.fixture
def fake_root(run_dir, monkeypatch):
    def patched(profile=None, config=None):
        return DataRoots("fake", {"scannet_scans": run_dir / "scans"}, run_dir / "none.yaml")
    monkeypatch.setattr(scannet_mod, "roots", patched)
    monkeypatch.setattr(scannet_mod.DatasetAdapter, "root", lambda self, profile=None: patched()[self.root_key])
    return run_dir


def test_ply_reader_fast_path_matches_plyfile_and_ascii_fallback(run_dir):
    rng = np.random.default_rng(1)
    xyz = rng.normal(size=(64, 3)).astype(np.float32)
    rgb = rng.integers(0, 256, (64, 3), dtype=np.uint8)
    _write_ply(run_dir / "b.ply", xyz, rgb)
    _write_ply(run_dir / "a.ply", xyz, rgb, ascii_fmt=True)
    from plyfile import PlyData
    fast = read_ply_vertices(run_dir / "b.ply")
    ref = PlyData.read(str(run_dir / "b.ply"))["vertex"].data
    asc = read_ply_vertices(run_dir / "a.ply")
    for name in ("x", "y", "z", "red", "green", "blue"):
        assert np.array_equal(fast[name], ref[name])
        assert np.allclose(asc[name], ref[name], atol=1e-6)
    (run_dir / "bad.ply").write_bytes(b"not a ply\n")
    with pytest.raises(ValueError):
        read_ply_vertices(run_dir / "bad.ply")


def test_axis_alignment_applied_or_absent(fake_root):
    line = "axisAlignment = 0 -1 0 1  1 0 0 2  0 0 1 -0.5  0 0 0 1"
    xyz, rgb = _fake_scene(fake_root, line)
    s = load_scene("scannet", "scene0999_00", sidecar_dir=fake_root / "sc")
    a = np.array([[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, -0.5], [0, 0, 0, 1]], float)
    assert np.allclose(s.xyz, xyz.astype(np.float64) @ a[:3, :3].T + a[:3, 3])
    assert np.array_equal(s.rgb, rgb) and s.meta["profile"] == "fake"
    assert get_adapter("scannet").list_scenes() == ["scene0999_00"]
    assert get_adapter("scannet").list_scenes(split="val") == []
    assert_no_gt_reachable(s)
    m = json.loads(open(s.gt_sidecar_path).read())
    assert m["gt_files"] == {} and m["label_map"] is None  # no GT files in the fake scene; nothing invented

    (fake_root / "scans" / "scene0999_00" / "scene0999_00.txt").write_text("sceneType = Test\n")
    s2 = load_scene("scannet", "scene0999_00", write_sidecar=False)
    assert np.array_equal(s2.xyz, xyz.astype(np.float64)) and s2.gt_sidecar_path is None
    assert s2.meta["axis_alignment"] == "absent" and s2.coord.source_to_world_matrix().tolist() == np.eye(4).tolist()
