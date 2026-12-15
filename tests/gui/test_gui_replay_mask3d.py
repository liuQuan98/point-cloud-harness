"""GUI replay of a Mask3D run, with and without the mask file. The GUI never runs Mask3D: proposal sets come from the
run's own ``artifacts/ps_<n>.npz``; the mask file (a replay pack's ``<pack>/mask3d/...`` or the local cache) is only
reported, and used to rebuild a proposal set whose artifact is missing. Scripted mock-LLM run on the real stack with
fake masks under the checkpoint ``fake_ckpt``; stand-in gui widgets for the app-level check; no network."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from gui_helpers import REPO, egl_available, scripted_run, shared_offscreen

from pcharness.gui.locked3d import MembershipResolver
from pcharness.segment.mask3d_runs import find_run_masks, pack_relpath, rebuild_proposal_set, replay_note, run_usage

TASK = "run1"
CK = "fake_ckpt"
SCRIPT = ['candidate.propose {"scale":"mask3d"}',
          'select.from_candidates {"handles":["ps:1/c:2"]}',
          'answer.final {"answer":"1 m","grounding":[{"handle":"prev:1","role":"target"}],"confidence":0.3,'
          '"limitations":"scripted"}']


@pytest.fixture(scope="module")
def packed():
    """``(pack root, packed run dir, the same pack without its mask3d dir, cache)``: one Mask3D (masks) run laid out
    as a replay pack (``<pack>/<exp>/<run>`` + ``<pack>/mask3d/<ckpt>/<fp>.npz``)."""
    from pcharness.scene import fixtures
    from pcharness.scene.transform import fingerprint_of
    from pcharness.segment.mask3d_proposals import load_source
    from pcharness.testing.mask3d import write_fake_masks

    d = REPO / "outputs" / "pytest" / "gui_replay_mask3d"
    if d.exists():
        shutil.rmtree(d)
    sc = fixtures.make("boxes3")
    n = sc.n_points
    cache = d / "cache"
    mf = write_fake_masks(cache, [np.arange(0, n // 3), np.arange(n // 3, 2 * n // 3), np.arange(0, 2 * n // 3)],
                          [0.9, 0.8, 0.6], [0, 1, 2], fingerprint=fingerprint_of(sc), checkpoint_id=CK,
                          label_names=["a", "b", "c"], n_points=n, scene_id=sc.scene_id, score_min=0.5)
    src = load_source(sc, "masks", cache_root=cache, checkpoint_id=CK)
    assert src.available
    rd = scripted_run(d / "runs" / "gm" / TASK, SCRIPT, scene=sc, mask3d=src,
                      config={"proposal_mask3d": "masks", "mask3d": src.describe()})
    pack = d / "pack"
    shutil.copytree(rd, pack / "gm" / TASK)
    rel = pack_relpath(CK, fingerprint_of(sc))
    (pack / rel).parent.mkdir(parents=True)
    shutil.copyfile(mf, pack / rel)
    bare = d / "pack_without_masks"
    shutil.copytree(pack / "gm", bare / "gm")
    return pack, pack / "gm" / TASK, bare / "gm" / TASK, cache


def _events(rd: Path) -> list[dict]:
    return [json.loads(x) for x in (rd / "events.jsonl").read_text(encoding="utf-8").splitlines()]


def test_replay_finds_the_mask_file_in_the_pack_or_the_cache(packed, run_dir):
    pack, rd, bare, cache = packed
    u = run_usage(rd)
    ms, where = find_run_masks(rd, u, cache_root=run_dir / "empty_cache")
    assert where == "pack" and ms.n_masks == 3 and ms.digest() == u.content_sha256
    assert replay_note(u, ms, where) == ("Mask3D run (masks only, used 1 time): Mask3D masks available (3 masks, "
                                         "from the pack).")
    # without the file: the replay still works and says so
    ms, why = find_run_masks(bare, cache_root=run_dir / "empty_cache")
    assert ms is None and "not in this pack or the local cache" in why
    note = replay_note(run_usage(bare), ms, why)
    assert note == "Mask3D run (masks only, used 1 time): Mask3D masks not available here; proposals shown from the " \
                   "run's records." and len(note) <= 160
    # the server's local cache works as well
    ms, where = find_run_masks(bare, cache_root=cache)
    assert where == "cache" and ms.n_masks == 3
    # a run outside the Mask3D conditions has no note
    assert replay_note(None, None, "") is None


def test_replay_memberships_prefer_the_run_artifacts(packed, run_dir):
    pack, rd, bare, _ = packed
    with np.load(rd / "artifacts" / "ps_1.npz") as z:
        want = {k: np.asarray(z[f"c{k}"]) for k in (1, 2, 3)}
    # the artifact holds the memberships: shown with and without the mask file
    for d in (rd, bare):
        res = MembershipResolver.from_run_dir(d, _events(d))
        assert all(np.array_equal(res(f"ps:1/c:{k}"), want[k]) for k in want)
    # an artifact gone (e.g. an old or trimmed run dir): rebuilt from the mask file when exact, else not shown
    cut = run_dir / "pack" / "gm" / TASK
    shutil.copytree(rd, cut)
    (run_dir / "pack" / "mask3d").mkdir()
    shutil.copytree(pack / "mask3d", run_dir / "pack" / "mask3d", dirs_exist_ok=True)
    (cut / "artifacts" / "ps_1.npz").unlink()
    u = run_usage(cut)
    ms, where = find_run_masks(cut, u)
    assert where == "pack"
    res = MembershipResolver.from_run_dir(cut, _events(cut), u, ms)
    assert all(np.array_equal(res(f"ps:1/c:{k}"), want[k]) for k in want)
    assert MembershipResolver.from_run_dir(cut, _events(cut))("ps:1/c:1") is None
    assert rebuild_proposal_set(cut, 2, u, ms, ms.n_points) is None          # no such mask3d set
    u.calls[0].n_candidates = 2                                              # recorded count disagrees
    assert rebuild_proposal_set(cut, 1, u, ms, ms.n_points) is None


def _app(run, monkeypatch):
    from test_gui_app import _fake_gui

    import pcharness.cli.session as session
    import pcharness.gui.truth as truth_mod
    from pcharness.gui import app as app_mod
    from pcharness.gui.controller import GuiConfig, MainThreadQueue
    from pcharness.scene import SceneStore, fixtures

    monkeypatch.setattr(session, "load_store", lambda scene, voxel_m=None: SceneStore(fixtures.make("boxes3"), seed=0))
    monkeypatch.setattr(truth_mod, "find_manifests", lambda tid, run_dir=None, levels=4: None)
    monkeypatch.setenv("PCH_MASK3D_CACHE", str(Path(run).parents[3] / "no_cache_here"))
    g, _ = _fake_gui()
    return app_mod.GuiApp(GuiConfig(scene="auto"), str(run), gui=g, post=MainThreadQueue(),
                          scene=shared_offscreen().scene)


@pytest.mark.skipif(not egl_available(), reason="no headless EGL for Open3D OffscreenRenderer here")
def test_gui_replay_with_and_without_the_mask_file(packed, monkeypatch):
    _, rd, bare, _ = packed
    app = _app(rd, monkeypatch)
    assert app.mask3d_masks is not None and "masks available (3 masks, from the pack)" in app.mask3d_note
    assert app.status == app.mask3d_note and app.scene_warning is None
    assert app._resolver()("ps:1/c:2") is not None
    app = _app(bare, monkeypatch)
    assert app.mask3d_masks is None and "not available here" in app.mask3d_note and app.status == app.mask3d_note
    with np.load(bare / "artifacts" / "ps_1.npz") as z:
        assert np.array_equal(app._resolver()("ps:1/c:2"), z["c2"])     # the run's own records
