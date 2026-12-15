"""Fill the Mask3D mask cache (``outputs/cache/mask3d/<ckpt>/<fingerprint>.npz``) for benchmark scenes.

Scenes are loaded exactly as benchmark episodes load them (ScanNet: every vertex, axis-aligned), so the cache keys
match the plain-scene fingerprints the ``mask3d`` proposal scale looks up; a scan cached as ``scannet:<scan>`` is found
under its neutral id too. Other adapters load with their defaults (S3DIS: 2 cm voxels). Positions and colours only;
no ground truth is read. Needs the ``pcharness-mask3d`` env and one GPU (``PCH_MASK3D_GPU``, default 0). Scenes
already cached are skipped. ::

    python pcharness/eval/scripts/mask3d_precompute.py --subset release_v1                 # every scan of the subset
    python pcharness/eval/scripts/mask3d_precompute.py --subset release_v1 --bench scanqa,pope --limit 5 --dry-run
    python pcharness/eval/scripts/mask3d_precompute.py --scenes scannet:scene0011_00 s3dis:Area_5/office_19

Checkpoints follow the policy ``heldout_area`` (the default; :func:`pcharness.segment.mask3d.checkpoint_for`): each
scene uses the checkpoint that never saw it (ScanNet -> ``scannet200_val``, S3DIS ``Area_k`` -> ``s3dis_area{k}``).
``--checkpoint ID`` forces one checkpoint for every scene.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]  # the repo root (this file: pcharness/eval/scripts/)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pcharness.data import load_scene  # noqa: E402
from pcharness.segment import mask3d  # noqa: E402


def subset_scenes(subset: str, benches: str | None = None, profile: str | None = None) -> list[tuple[str, str]]:
    """``[("scannet", scan)]`` of the items of a shipped subset (sorted, unique)."""
    from pcharness.eval.bench.loaders import gt_rows
    from pcharness.eval.bench.sample import subset_rows

    want: dict[str, set[str]] = {}
    for r in subset_rows(subset, benches, profile):
        want.setdefault(r["bench"], set()).add(str(r["id"]))
    scans = {str(g["scene"]) for b, ids in want.items() for g in gt_rows(b, profile) if str(g["id"]) in ids}
    return [("scannet", s) for s in sorted(scans)]


def scene_list(args: argparse.Namespace) -> list[tuple[str, str]]:
    """``[(adapter, scene_id)]`` from ``--scenes`` or ``--subset``."""
    if args.scenes:
        out = [tuple(s.split(":", 1)) for s in args.scenes]  # type: ignore[misc]
    else:
        out = subset_scenes(args.subset, args.bench, args.profile)
    return out[: args.limit] if args.limit else out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--subset", help="a shipped benchmark subset (pcharness/eval/bench/subsets/<name>.json)")
    p.add_argument("--bench", default=None, help="with --subset: only these benchmarks (comma list)")
    p.add_argument("--scenes", nargs="*", help="explicit adapter:scene_id items")
    p.add_argument("--profile", default=None, help="data profile (default: configs/data.yaml)")
    p.add_argument("--checkpoint", default=mask3d.DEFAULT_POLICY,
                   help="policy (heldout_area, the default) or a checkpoint id forced for every scene")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--timeout", type=float, default=mask3d.DEFAULT_TIMEOUT_S)
    p.add_argument("--dry-run", action="store_true", help="list what would run")
    a = p.parse_args(argv)
    if not a.scenes and not a.subset:
        p.error("give --subset NAME or --scenes")
    todo = scene_list(a)
    n_new = n_hit = n_fail = 0
    t_all = time.time()
    for ad, sid in todo:
        try:
            ckpt = mask3d.checkpoint_for(f"{ad}:{sid}", a.checkpoint)
        except mask3d.Mask3DError as e:
            print(f"skip {ad}:{sid}: {e}")
            continue
        sc = load_scene(ad, sid, **({"profile": a.profile} if a.profile else {}))
        hit = mask3d.lookup(sc, ckpt)
        if hit is not None:
            n_hit += 1
            print(f"cached {ad}:{sid} [{ckpt}] {hit.name}")
            continue
        if a.dry_run:
            print(f"would run {ad}:{sid} [{ckpt}] ({sc.n_points} points)")
            continue
        t0 = time.time()
        try:
            path = mask3d.ensure_masks(sc, ckpt, timeout_s=a.timeout)
        except mask3d.Mask3DError as e:
            n_fail += 1
            print(f"FAILED {ad}:{sid} [{ckpt}]: {e}\n{e.stderr[-1500:]}")
            continue
        ms = mask3d.load_masks(path)
        n_new += 1
        print(f"done {ad}:{sid} [{ckpt}] {sc.n_points} pts -> {ms.n_masks} masks, worker {ms.meta['runtime_s']:.1f} s, "
              f"wall {time.time() - t0:.1f} s")
    print(f"{n_new} computed, {n_hit} already cached, {n_fail} failed in {time.time() - t_all:.0f} s")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
