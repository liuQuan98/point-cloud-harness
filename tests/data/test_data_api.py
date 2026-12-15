"""pcharness.data API details: ``list_scenes(profile=None, split=None)`` on the base class and every shipped
adapter, a public ``atomic_save_npy``, and absent roots stay ``None``."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

from pcharness.data import DatasetAdapter, atomic_save_npy, get_adapter, list_adapters, roots
from pcharness.data import s3dis
from pcharness.scene import fixtures

SHIPPED = ("synthetic", "s3dis", "scannet", "structured3d")


def test_list_scenes_signature_on_base_and_every_adapter():
    assert set(SHIPPED) <= set(list_adapters())
    base = inspect.signature(DatasetAdapter.list_scenes)
    assert list(base.parameters)[1:] == ["profile", "split"]
    assert all(base.parameters[p].default is None for p in ("profile", "split"))
    for name in SHIPPED:
        cls = type(get_adapter(name))
        assert cls.list_scenes is not DatasetAdapter.list_scenes, name  # every shipped adapter implements it
        sig = inspect.signature(cls.list_scenes)
        assert list(sig.parameters)[1:3] == ["profile", "split"], name
        assert all(sig.parameters[p].default is None for p in ("profile", "split")), name


def test_base_list_scenes_raises_not_implemented():
    class Bare(DatasetAdapter):
        name, version = "bare_test", "0"

        def load(self, scene_id, **opts):  # pragma: no cover
            raise AssertionError

    with pytest.raises(NotImplementedError):
        Bare().list_scenes()
    with pytest.raises(NotImplementedError):
        Bare().list_scenes(None, split="val")


def test_synthetic_and_s3dis_split(run_dir):
    syn = get_adapter("synthetic")
    assert syn.list_scenes() == syn.list_scenes(None, None) == sorted(fixtures.NAMES)
    with pytest.raises(ValueError):
        syn.list_scenes(split="val")
    with pytest.raises(ValueError):
        get_adapter("s3dis").list_scenes(split="Area_7")
    # a tiny fake S3DIS root through a test config (datasets stay read-only)
    for room in ("Area_1/office_1", "Area_5/office_19", "Area_5/hallway_2"):
        d = run_dir / "S3DIS" / room
        d.mkdir(parents=True)
        np.save(d / "coord.npy", np.zeros((1, 3), np.float32))
    cfg = run_dir / "data.yaml"
    cfg.write_text(f"fixture:\n  s3dis: {run_dir / 'S3DIS'}\n")

    class _A(s3dis.S3DISAdapter):
        def root(self, profile=None):
            return roots(profile, config=cfg)[self.root_key]

    a = _A()
    assert a.list_scenes("fixture") == ["Area_1/office_1", "Area_5/hallway_2", "Area_5/office_19"]
    assert a.list_scenes("fixture", split="Area_5") == ["Area_5/hallway_2", "Area_5/office_19"]
    assert a.list_scenes("fixture", split="Area_2") == []


def test_atomic_save_npy(run_dir):
    p = run_dir / "sub" / "a.npy"
    out = atomic_save_npy(p, np.arange(5, dtype=np.int64))
    assert out == p and np.array_equal(np.load(p), np.arange(5))
    atomic_save_npy(str(p), np.arange(3))  # overwrite, str path
    assert np.array_equal(np.load(p), np.arange(3))
    assert sorted(x.name for x in p.parent.iterdir()) == ["a.npy"]  # no temporary file left behind
    with pytest.raises(ValueError):
        atomic_save_npy(run_dir / "obj.npy", np.array([object()], dtype=object))  # no pickles
    assert not [x for x in run_dir.iterdir() if x.name.startswith(".obj.npy")]
    # the private duplicate delegates to it (and still skips an identical rewrite)
    src = inspect.getsource(s3dis._save_npy_atomic)
    assert "atomic_save_npy(" in src and "os.replace" not in src
    q = run_dir / "b.npy"
    s3dis._save_npy_atomic(q, np.arange(4))
    m = q.stat().st_mtime_ns
    s3dis._save_npy_atomic(q, np.arange(4))
    assert q.stat().st_mtime_ns == m


def test_absent_roots_are_none(run_dir):
    cfg = run_dir / "data.yaml"
    cfg.write_text("p:\n  s3dis: /abs/s3dis\n  scannet_scans:\n  nr3d: ~\n  missing_dir: /definitely/not/here\n")
    r = roots("p", config=cfg)
    assert r.get("s3dis") == Path("/abs/s3dis")
    assert r.get("scannet_scans") is None and r.get("nr3d") is None and r.get("sqa3d") is None  # null / unconfigured
    assert r.get("missing_dir") == Path("/definitely/not/here")  # existence is not checked
    with pytest.raises(KeyError):
        r["nr3d"]
    assert "absent or unconfigured root" in roots.__doc__ and "None" in roots.__doc__
