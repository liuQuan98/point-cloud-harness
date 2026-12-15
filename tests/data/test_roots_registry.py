"""Dataset roots, adapter registry, voxel rule, and the no-hard-coded-paths rule."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from pcharness.data import (
    DatasetAdapter,
    LoadedScene,
    get_adapter,
    list_adapters,
    load_scene,
    profiles,
    register_adapter,
    roots,
    voxel_representatives,
)
from pcharness.data.roots import REPO_ROOT
from pcharness.scene import fixtures


def _cfg(run_dir: Path) -> Path:
    p = run_dir / "data.yaml"
    p.write_text("profile: default\ndefault:\n  s3dis: data/S3DIS\n  other: /abs/x\n"
                 "small:\n  s3dis: data/small/S3DIS\n")
    return p


def test_profile_selection(run_dir, monkeypatch):
    monkeypatch.delenv("PCH_DATA_PROFILE", raising=False)
    monkeypatch.delenv("PCH_DATA_LOCAL", raising=False)
    cfg = _cfg(run_dir)
    r = roots(config=cfg)
    assert r.profile == "default" and r["s3dis"] == REPO_ROOT / "data/S3DIS"  # relative -> repo root
    assert r["other"] == Path("/abs/x")
    monkeypatch.setenv("PCH_DATA_PROFILE", "small")
    assert roots(config=cfg).profile == "small"
    assert roots("default", config=cfg).profile == "default"  # explicit argument wins
    with pytest.raises(ValueError):
        roots("nonexistent", config=cfg)
    with pytest.raises(ValueError):
        roots("profile", config=cfg)  # the reserved key is not a profile
    with pytest.raises(KeyError):
        roots("small", config=cfg)["scanrefer"]


def test_local_override(run_dir, monkeypatch):
    monkeypatch.delenv("PCH_DATA_PROFILE", raising=False)
    cfg = _cfg(run_dir)
    local = run_dir / "data.local.yaml"
    local.write_text("profile: mine\nmine:\n  s3dis: /data/s3dis\n  scanqa: ~/ScanQA\n"
                     "default:\n  other: /abs/y\n  s3dis: null\n")
    monkeypatch.setenv("PCH_DATA_LOCAL", str(local))
    r = roots(config=cfg)
    assert r.profile == "mine" and r.config == local
    assert r["s3dis"] == Path("/data/s3dis") and r["scanqa"] == Path("~/ScanQA").expanduser()
    d = roots("default", config=cfg)
    assert d["other"] == Path("/abs/y") and d.get("s3dis") is None  # merged key by key; null unsets
    assert profiles(cfg) == ["default", "mine", "small"]
    monkeypatch.setenv("PCH_DATA_LOCAL", str(run_dir / "missing.yaml"))
    with pytest.raises(FileNotFoundError):
        roots(config=cfg)


def test_real_config_template():
    """The committed template: a default profile with one key per download (relative placeholders)."""
    import yaml

    from pcharness.data.roots import DEFAULT_CONFIG

    doc = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    assert doc["profile"] == "default" and "default" in doc
    keys = {"scannet_scans", "scanqa", "sqa3d_original", "real3dqa", "scanreqa", "pope3d", "msqa", "scanrefer",
            "multi3drefer", "scan2cap_mask3d"}
    assert keys <= set(doc["default"])
    assert all(not str(v).startswith("/") for v in doc["default"].values())
    for prof in profiles():
        assert all(p.is_absolute() for p in roots(prof).values())


def test_registry_and_synthetic_adapter():
    assert {"s3dis", "synthetic"} <= set(list_adapters())
    s = load_scene("synthetic", "boxes3")
    assert s is fixtures.make("boxes3")
    assert get_adapter("synthetic").list_scenes() == sorted(fixtures.NAMES)
    with pytest.raises(KeyError):
        get_adapter("nope")

    @register_adapter
    class Tiny(DatasetAdapter):
        name, version = "tiny_test", "0"

        def load(self, scene_id, **opts):
            from pcharness.contracts import CoordinateContract
            return LoadedScene(xyz=np.zeros((2, 3)), rgb=None, normals=None, coord=CoordinateContract(),
                               source_index=np.arange(2), scene_id=f"tiny_test:{scene_id}", adapter=self.name,
                               adapter_version=self.version)

    assert load_scene("tiny_test", "a").n_points == 2


def test_voxel_representative_rule():
    v = 1.0
    xyz = np.array([
        [0.1, 0.1, 0.1],   # 0  voxel (0,0,0), far from centre
        [0.5, 0.5, 0.4],   # 1  nearest to centre (0.5,0.5,0.5): d=0.1
        [0.5, 0.5, 0.6],   # 2  tie with 1 (d=0.1) -> smaller index 1 wins
        [1.5, 0.5, 0.5],   # 3  voxel (1,0,0), exactly at centre
        [-0.5, 0.5, 0.5],  # 4  voxel (-1,0,0): grid is anchored at the origin, negatives floor down
        [1.9, 0.9, 0.9],   # 5  voxel (1,0,0), farther
    ])
    assert voxel_representatives(xyz, v).tolist() == [1, 3, 4]
    perm = np.array([5, 2, 0, 4, 1, 3])
    got = perm[voxel_representatives(xyz[perm], v)]
    assert sorted(got.tolist()) == [2, 3, 4]  # the tie now goes to original row 2 (smaller index after permuting)
    with pytest.raises(ValueError):
        voxel_representatives(xyz, 0.0)


def test_no_hard_coded_dataset_paths():
    offenders = []
    for pkg in ("scene", "data"):
        for p in (REPO_ROOT / "pcharness" / pkg).rglob("*.py"):
            if re.search(r"(?<![\w.])/(?:media|mnt|home)/", p.read_text(encoding="utf-8")):
                offenders.append(str(p))
    assert not offenders
