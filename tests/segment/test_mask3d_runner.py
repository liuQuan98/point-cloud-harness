"""Mask3D runner (cache, subprocess worker, validation) with a fake worker, and the mask-file reader.

No torch and no GPU: the worker is ``fake_mask3d_worker.py`` run with this interpreter. The real worker is
exercised only by ``test_gpu_smoke`` (skipped unless ``PCH_MASK3D_ENV=1``).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from pcharness.contracts import Command
from pcharness.scene import SceneStore, fixtures
from pcharness.segment import mask3d
from pcharness.segment.mask3d import Mask3DError

FAKE = Path(__file__).resolve().parent / "fake_mask3d_worker.py"
PY = [sys.executable, "-I"]


@pytest.fixture(scope="module")
def scene():
    return fixtures.make("boxes3")


@pytest.fixture
def fake(run_dir, monkeypatch):
    """Run the fake worker in ``mode``; returns ``(call(mode, **kw) -> Path, calls() -> list[str], cache dir)``."""
    calls = run_dir / "calls.txt"
    monkeypatch.setenv("FAKE_MASK3D_CALLS", str(calls))
    cache = run_dir / "cache"

    def call(target, mode="ok", **kw):
        monkeypatch.setenv("FAKE_MASK3D_MODE", mode)
        return mask3d.ensure_masks(target, "scannet200_val", cache=cache, python_cmd=PY, worker=FAKE, **kw)

    def n_calls():
        return calls.read_text().split() if calls.exists() else []

    return call, n_calls, cache


def _leftovers(cache: Path) -> list[str]:
    return sorted(p.name for p in cache.rglob(".tmp_*")) if cache.exists() else []


def test_miss_then_hit(scene, fake):
    call, calls, cache = fake
    fp = mask3d.plain_fingerprint(scene)
    assert mask3d.lookup(scene, "scannet200_val", cache) is None
    p = call(scene)
    assert p == cache / "scannet200_val" / f"{fp}.npz" and p.is_file()
    assert calls() == ["ok"]
    ms = mask3d.load_masks(p, n_points=scene.n_points, geometry_fingerprint=fp, checkpoint_id="scannet200_val")
    assert ms.n_masks == 4 and ms.meta["scene_id"] == scene.scene_id
    # second call: cache hit, the worker is not started (a failing mode would raise)
    assert call(scene, mode="fail") == p and calls() == ["ok"]
    assert mask3d.lookup(scene, "scannet200_val", cache) == p
    assert mask3d.lookup(fp, "scannet200_val", cache) == p
    assert _leftovers(cache) == []


def test_store_and_rev0_key(scene, fake):
    """A SceneStore is keyed by its scene as loaded, even after an ID-changing edit."""
    call, _, cache = fake
    store = SceneStore(scene)
    fp0 = store.state.geometry_fingerprint
    ids = [int(i) for i in range(10)]
    prov = {"tool": "test"}
    r = store.commit(Command.create("c1", "selection.create",
                                    {"kind": "sel", "ids": ids, "name": "s", "provenance": prov}, store.state.rev))
    assert r.ok
    assert store.commit(Command.create("c2", "points.delete", {"handle": "sel:1"}, store.state.rev)).ok
    assert store.state.geometry_fingerprint != fp0
    assert mask3d.plain_fingerprint(store) == fp0 == mask3d.plain_fingerprint(scene)
    assert call(store).name == f"{fp0}.npz"


def test_score_min_and_max_masks_passed(scene, fake, run_dir, monkeypatch):
    call, _, _ = fake
    argf = run_dir / "args.txt"
    monkeypatch.setenv("FAKE_MASK3D_ARGS", str(argf))
    ms = mask3d.load_masks(call(scene, score_min=0.6, max_masks=1, min_voxels=7, nms_iou=0.5))
    assert ms.n_masks == 1 and ms.score_min == pytest.approx(0.6) and float(ms.scores[0]) == pytest.approx(0.9)
    args = argf.read_text().split()
    for flag, val in (("--checkpoint", "scannet200_val"), ("--max-masks", "1"), ("--min-voxels", "7"),
                      ("--nms-iou", "0.5"), ("--score-min", "0.6")):
        assert args[args.index(flag) + 1] == val


def test_defaults_not_passed_when_unset(scene, fake, run_dir, monkeypatch):
    call, _, _ = fake
    argf = run_dir / "args.txt"
    monkeypatch.setenv("FAKE_MASK3D_ARGS", str(argf))
    call(scene)
    args = argf.read_text().split()
    assert "--score-min" not in args and "--min-voxels" not in args and "--nms-iou" not in args


# ---------------------------------------------------------------------------------------------------- worker helpers
# (numpy/scipy only, importable in the harness env)


def test_postfilter_min_voxels_and_nms():
    from pcharness.segment.mask3d_worker import postfilter

    masks = [np.arange(0, 100), np.arange(0, 95), np.arange(200, 210), np.arange(300, 400), np.arange(0, 50)]
    scores = np.array([0.5, 0.9, 0.8, 0.4, 0.7])
    sizes = np.array([100, 95, 10, 100, 50])
    assert postfilter(masks, scores, sizes, 500) == [1, 2, 4, 0, 3]                 # score order, nothing dropped
    assert postfilter(masks, scores, sizes, 500, min_voxels=20) == [1, 4, 0, 3]
    # NMS 0.75: mask 0 (IoU 0.95 with mask 1) goes; mask 4 (IoU 50/95 ~ 0.53) stays
    assert postfilter(masks, scores, sizes, 500, nms_iou=0.75) == [1, 2, 4, 3]
    assert postfilter(masks, scores, sizes, 500, nms_iou=0.5) == [1, 2, 3]
    assert postfilter([], np.zeros(0), np.zeros(0), 10, 5, 0.5) == []


def test_components_match_single_linkage():
    from pcharness.segment.mask3d_worker import components

    rng = np.random.default_rng(0)
    a = rng.normal(0, 0.1, (300, 3))
    b = rng.normal(0, 0.1, (300, 3)) + [3.0, 0, 0]
    c = np.array([[1.4, 0, 0], [1.6, 0, 0]])          # bridge-free pair between the blobs
    lab = components(np.concatenate([a, b, c]), 0.6)
    assert len(set(lab[:300])) == 1 and len(set(lab[300:600])) == 1 and lab[0] != lab[300]
    assert lab[600] == lab[601] and lab[600] not in (lab[0], lab[300])
    flat = np.c_[rng.uniform(0, 1, (200, 2)), np.zeros(200)]   # degenerate (coplanar) input
    assert len(set(components(flat, 0.5))) == 1
    assert components(np.zeros((1, 3)), 0.5).tolist() == [0]


@pytest.mark.parametrize("mode, needle", [
    ("bad_shape", "shape mismatch"),
    ("out_of_range", "out of range"),
    ("bad_fp", "geometry_fingerprint"),
    ("unsorted", "descending"),
    ("no_output", "no output"),
])
def test_validation_failures_leave_no_cache(scene, fake, mode, needle):
    call, _, cache = fake
    with pytest.raises(Mask3DError) as ei:
        call(scene, mode=mode)
    assert ei.value.code == "INVALID_OUTPUT" and needle in str(ei.value)
    assert mask3d.lookup(scene, "scannet200_val", cache) is None
    assert _leftovers(cache) == []


def test_worker_failure_reports_stderr(scene, fake):
    call, _, cache = fake
    with pytest.raises(Mask3DError) as ei:
        call(scene, mode="fail")
    assert ei.value.code == "WORKER_FAILED" and "out of memory" in ei.value.stderr
    assert "exited with 3" in str(ei.value)
    assert mask3d.lookup(scene, "scannet200_val", cache) is None


def test_timeout_kills_worker(scene, fake):
    call, _, cache = fake
    t0 = time.time()
    with pytest.raises(Mask3DError) as ei:
        call(scene, mode="sleep", timeout_s=1.0)
    assert ei.value.code == "TIMEOUT" and time.time() - t0 < 20
    assert mask3d.lookup(scene, "scannet200_val", cache) is None


def test_corrupt_cache_entry_is_not_recomputed(scene, fake):
    call, calls, cache = fake
    p = call(scene)
    p.write_bytes(b"not an npz")
    with pytest.raises(Mask3DError) as ei:
        call(scene)
    assert ei.value.code == "INVALID_OUTPUT" and calls() == ["ok"]


def test_temp_inputs_cleaned(scene, fake):
    call, _, _ = fake
    before = set((mask3d.REPO_ROOT / "outputs" / "tmp" / "mask3d").glob("run_*")) \
        if (mask3d.REPO_ROOT / "outputs" / "tmp" / "mask3d").exists() else set()
    call(scene)
    after = set((mask3d.REPO_ROOT / "outputs" / "tmp" / "mask3d").glob("run_*"))
    assert after <= before


def test_atomic_write_keeps_old_file_on_failed_replace(scene, fake, monkeypatch):
    """The cache entry appears only through os.replace of a complete staged copy: if that step fails nothing is
    left behind (no partial entry, no staged temp file)."""
    call, _, cache = fake

    def boom(src, dst):
        raise OSError("disk full (simulated)")

    monkeypatch.setattr(mask3d.os, "replace", boom)
    with pytest.raises(OSError):
        call(scene)
    assert mask3d.lookup(scene, "scannet200_val", cache) is None and _leftovers(cache) == []


def test_available_reports_missing_env_and_unknown_checkpoint(monkeypatch):
    ok, why = mask3d.available("scannet200_val", env_name="pch-no-such-env-xyz")
    assert not ok and "not found" in why
    ok, why = mask3d.available("no_such_ckpt")
    assert not ok and "unknown" in why
    monkeypatch.setenv("PCH_MASK3D_CKPT_DIR", "/nonexistent/pch_ckpts")
    ok, why = mask3d.available("scannet200_val")
    assert not ok and ("missing" in why or "not found" in why)


def test_ensure_masks_unavailable_without_env(scene, run_dir):
    with pytest.raises(Mask3DError) as ei:
        mask3d.ensure_masks(scene, "scannet200_val", cache=run_dir / "cache", env_name="pch-no-such-env-xyz")
    assert ei.value.code == "UNAVAILABLE" and "not found" in str(ei.value)
    with pytest.raises(Mask3DError) as ei:
        mask3d.ensure_masks(scene, "nope", cache=run_dir / "cache", python_cmd=PY, worker=FAKE)
    assert ei.value.code == "UNAVAILABLE"


def test_registry_is_torch_free():
    """Importing the runner (and through it the worker's registry) never imports torch."""
    assert "torch" not in sys.modules and "MinkowskiEngine" not in sys.modules
    assert {"scannet200_val", "scannet_val", "s3dis_area5"} <= set(mask3d.CHECKPOINTS)
    for ck in mask3d.CHECKPOINTS.values():
        assert 0 <= ck["score_min"] < 1 and ck["file"].endswith(".ckpt")


# ---------------------------------------------------------------------------------------------------- reader


def _meta(n, **kw):
    m = {"checkpoint_id": "scannet200_val", "mask3d_commit": "x", "config": {}, "scene_id": "synthetic:t",
         "n_points": n, "geometry_fingerprint": "f" * 64, "label_names": ["chair", "table", "door"],
         "score_min": 0.1, "created": "2026-11-13T00:00:00Z", "runtime_s": 1.5}
    m.update(kw)
    return m


def test_reader_round_trip(run_dir):
    masks = [np.array([5, 1, 3, 3]), np.array([0, 2]), np.array([9, 8, 7, 6])]
    p = mask3d.write_masks(run_dir / "m.npz", masks, [0.4, 0.95, 0.6], [2, 0, 1], _meta(10))
    ms = mask3d.load_masks(p, n_points=10, geometry_fingerprint="f" * 64, checkpoint_id="scannet200_val")
    assert ms.n_masks == 3 and ms.n_points == 10
    assert ms.scores.dtype == np.float32 and ms.labels.dtype == np.int32 and ms.indices.dtype == np.int64
    assert np.allclose(ms.scores, [0.95, 0.6, 0.4])
    assert ms.mask(0).tolist() == [0, 2] and ms.mask(1).tolist() == [6, 7, 8, 9] and ms.mask(2).tolist() == [1, 3, 5]
    assert [ms.label_name(k) for k in range(3)] == ["chair", "table", "door"]
    assert ms.above(0.5) == [0, 1] and ms.score_min == pytest.approx(0.1)
    assert not ms.indices.flags.writeable
    with pytest.raises(IndexError):
        ms.mask(3)
    with np.load(p, allow_pickle=False) as z:  # plain numpy can read it without pickle
        assert set(z.files) == {"indptr", "indices", "scores", "labels", "__meta__"}
        assert z["__meta__"].shape == () and z["indptr"].dtype == np.int64


def test_reader_empty_set(run_dir):
    p = mask3d.write_masks(run_dir / "e.npz", [], [], [], _meta(4))
    ms = mask3d.load_masks(p)
    assert ms.n_masks == 0 and ms.indptr.tolist() == [0] and ms.above(0.0) == []


@pytest.mark.parametrize("change, needle", [
    (lambda a: a.update(indptr=np.array([0, 3, 2, 4])), "non-decreasing"),
    (lambda a: a.update(indices=np.array([0, 2, 3, 1])), "sorted and unique"),
    (lambda a: a.update(labels=np.array([0, 7, 1], np.int32)), "label_names"),
    (lambda a: a.update(scores=np.array([0.5, np.nan, 0.1], np.float32)), "finite"),
    (lambda a: a["meta"].pop("score_min"), "missing"),
    (lambda a: a["meta"].update(format="other/1"), "format"),
])
def test_validate_rejects(change, needle):
    a = {"indptr": np.array([0, 1, 2, 4]), "indices": np.array([0, 2, 1, 3]), "scores": np.array([0.9, 0.5, 0.1],
         np.float32), "labels": np.array([0, 1, 2], np.int32), "meta": {**_meta(4), "format": mask3d.FORMAT}}
    mask3d.validate(a["indptr"], a["indices"], a["scores"], a["labels"], a["meta"])
    change(a)
    with pytest.raises(Mask3DError, match=needle):
        mask3d.validate(a["indptr"], a["indices"], a["scores"], a["labels"], a["meta"])


def test_validate_expectations():
    ip, ix = np.array([0, 2]), np.array([0, 1])
    sc, lb = np.array([0.5], np.float32), np.array([0], np.int32)
    meta = {**_meta(4), "format": mask3d.FORMAT}
    with pytest.raises(Mask3DError, match="n_points"):
        mask3d.validate(ip, ix, sc, lb, meta, n_points=5)
    with pytest.raises(Mask3DError, match="checkpoint_id"):
        mask3d.validate(ip, ix, sc, lb, meta, checkpoint_id="s3dis_area5")
    with pytest.raises(Mask3DError, match="geometry_fingerprint"):
        mask3d.validate(ip, ix, sc, lb, meta, geometry_fingerprint="0" * 64)


def test_cache_path_rejects_bad_ids():
    with pytest.raises(ValueError):
        mask3d.cache_path("../x", "f" * 64)
    assert mask3d.cache_path("s3dis_area5", "ab", "/r") == Path("/r/s3dis_area5/ab.npz")


# ---------------------------------------------------------------------------------------------------- GPU smoke


@pytest.mark.skipif(os.environ.get("PCH_MASK3D_ENV") != "1", reason="needs the pcharness-mask3d env and a GPU "
                    "(set PCH_MASK3D_ENV=1)")
def test_gpu_smoke(run_dir):
    """Real worker on the boxes3 fixture: a valid file keyed by the scene's fingerprint."""
    sc = fixtures.make("boxes3")
    ok, why = mask3d.available("scannet200_val")
    assert ok, why
    p = mask3d.ensure_masks(sc, "scannet200_val", cache=run_dir / "cache", score_min=0.0001, timeout_s=600)
    ms = mask3d.load_masks(p, n_points=sc.n_points, geometry_fingerprint=mask3d.plain_fingerprint(sc))
    assert ms.meta["mask3d_commit"] == mask3d.MASK3D_COMMIT and ms.meta["runtime_s"] > 0
    assert len(ms.label_names) == 200


# ---------------------------------------------------------------------------------------------------- policy


@pytest.mark.parametrize("scene_id, want", [
    ("scannet:scene0423_00", "scannet200_val"), ("s3dis:Area_1/hallway_3", "s3dis_area1"),
    ("s3dis:Area_5/office_19", "s3dis_area5"), ("s3dis:Area_6/office_2", "s3dis_area6"),
])
def test_checkpoint_policy_heldout_area(scene_id, want):
    assert mask3d.checkpoint_for(scene_id) == want == mask3d.checkpoint_for(scene_id, "heldout_area")
    assert want in mask3d.CHECKPOINTS


@pytest.mark.parametrize("scene_id", ["structured3d:scene_00000/485142", "synthetic:boxes3", "s3dis:Area_7/x", ""])
def test_checkpoint_policy_unavailable(scene_id):
    with pytest.raises(Mask3DError, match="no Mask3D checkpoint") as e:
        mask3d.checkpoint_for(scene_id)
    assert e.value.code == "UNAVAILABLE"


def test_checkpoint_policy_forced_and_scene_objects(scene):
    assert mask3d.checkpoint_for("s3dis:Area_2/office_1", "s3dis_area5") == "s3dis_area5"
    assert mask3d.checkpoint_for(scene, "fake_ckpt") == "fake_ckpt"
    store = SceneStore(scene, seed=0)
    with pytest.raises(Mask3DError):
        mask3d.checkpoint_for(store)          # synthetic scene id: none under the policy
    with pytest.raises(ValueError):
        mask3d.checkpoint_for(scene, "../x")


def test_load_source_computes_on_a_miss_for_the_plain_scene(scene, fake, monkeypatch):
    """On a cache miss ``load_source(compute=True)`` runs ``ensure_masks`` on the plain dataset scene (key: its
    fingerprint, under the policy's checkpoint); a second call is a cache hit."""
    import dataclasses

    from pcharness.segment.mask3d_proposals import load_source

    _, calls, cache = fake
    room = dataclasses.replace(scene, scene_id="scannet:scene9999_00")
    assert not load_source(room, "masks", cache_root=cache).available
    kw = {"python_cmd": PY, "worker": FAKE}
    src = load_source(room, "masks", cache_root=cache, compute=True, ensure_kw=kw)
    assert src.available and src.checkpoint_id == "scannet200_val" and src.masks.n_masks == 4
    assert src.masks.path == cache / "scannet200_val" / f"{mask3d.plain_fingerprint(scene)}.npz"
    assert load_source(room, "masks", cache_root=cache, compute=True, ensure_kw=kw).available
    assert calls() == ["ok"]
    # a failed computation becomes a reason, not an exception
    other = dataclasses.replace(scene, scene_id="scannet:scene9998_00", xyz=scene.xyz + 1.0)
    monkeypatch.setenv("FAKE_MASK3D_MODE", "fail")
    bad = load_source(other, "masks", cache_root=cache, compute=True, ensure_kw=kw)
    assert not bad.available and "WORKER_FAILED" in bad.reason
