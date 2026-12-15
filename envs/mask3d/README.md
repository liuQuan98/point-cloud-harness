# `pcharness-mask3d`: Mask3D environment, worker and cache

Mask3D runs in its own conda env so the harness env (`pcharness`, Python 3.11) never needs torch. The harness talks
to it through one subprocess per scene and a file cache:

```
pcharness (no torch)                         pcharness-mask3d (torch 2.0.1, CUDA 11.8)
pcharness/segment/mask3d.py  --conda run-->  pcharness/segment/mask3d_worker.py --in scene.npz --out masks.npz
   ensure_masks(store, ckpt) <--npz--------  (writes pch-mask3d/1; format in pcharness/segment/mask3d.py)
   -> outputs/cache/mask3d/<ckpt>/<geometry_fingerprint>.npz
```

Tested on Ubuntu 22.04 with an RTX 4090 (driver 550, gcc 11.4). All eight checkpoints load strictly and run. See [CHECKPOINTS.md](CHECKPOINTS.md) for sources, sha256 and training splits.

## Rebuild from scratch

```bash
bash envs/mask3d/build.sh     # conda env + Mask3D@11bd5ff + MinkowskiEngine@02fc608 (built) + pointnet2 (built)
bash envs/mask3d/fetch.sh     # checkpoints into outputs/models/mask3d/, sha256-verified
PCH_MASK3D_ENV=1 pytest -q tests/segment/test_mask3d_runner.py -k gpu_smoke   # real worker on a fixture
```

`build.sh` touches only the env, `third_party/` and `outputs/` (both gitignored); pip runs without a cache and
conda's package cache goes to `outputs/mask3d_build/conda_pkgs`. MinkowskiEngine takes about 10 minutes with 16
compile jobs.

| component | version | note |
|---|---|---|
| Python | 3.10.22 (conda-forge) | Mask3D targets 3.10 |
| torch | 2.0.1+cu118 | Mask3D pins 1.12.1+cu113; see "what failed" |
| CUDA toolkit (build) | 11.8 at `/usr/local/cuda-11.8` | first CUDA with native sm_89; arch list `8.6;8.9` |
| MinkowskiEngine | 0.5.4 @ `02fc608bea4c0549b0a7b00ca1bf15dee4a0b228` | built with `--force_cuda --blas=openblas`, **no patches** |
| torch-scatter | 2.1.1+pt20cu118 | prebuilt wheel |
| pointnet2 ops | from `third_party/Mask3D/third_party/pointnet2` | built |
| hydra-core / omegaconf | 1.3.2 / 2.3.0 | Mask3D pins 1.0.5 / 2.0.6 |
| Mask3D | `11bd5ff94477ff7194e9a7c52e9fae54d73ac3b5` (2023-10-29) | inference only |
| others | numpy 1.26.4, scipy 1.11.4, scikit-learn 1.3.2 | [requirements-lock.txt](requirements-lock.txt) |

Not installed because inference does not need them: PyTorch Lightning, detectron2, albumentations, volumentations,
open3d, wandb (the worker builds the model from `conf/model/mask3d.yaml` and loads the `state_dict` directly).

### What failed, and the workaround

1. **No CUDA 11.3 toolkit, and `/usr/local/cuda-11.7` has no `nvcc`.** Mask3D's recipe (torch 1.12.1+cu113) would
   compile the CUDA extensions with a mismatched nvcc, and CUDA < 11.8 cannot target sm_89. Workaround: torch
   2.0.1+cu118 with the system CUDA 11.8 toolkit, so nvcc and torch's CUDA match exactly; arch list `8.6;8.9`.
2. **MinkowskiEngine on recent CUDA** usually needs source patches (missing thrust includes, CUDA 12). On CUDA 11.8
   + gcc 11.4 + torch 2.0.1 it built unpatched; `ME.print_diagnostics()` reports CUDA 11.8 support. If you rebuild
   on CUDA 12.x you will need the usual thrust-header patches; stay on 11.8.
3. **Hydra 1.3 instantiates nested configs recursively**, so `Mask3D(config=...)` received an already-built
   backbone and failed ("Cannot instantiate config of type Res16UNet34C"). Workaround: `instantiate(cfg.model,
   _recursive_=False)` (hydra 1.0 semantics). Mask3D's own pins (hydra 1.0.5, omegaconf 2.0.6) were avoided because
   omegaconf 2.0.6's metadata (`PyYAML>=5.1.*`) is rejected by pip >= 24.1.
4. **`pcharness/segment/types.py` shadows the stdlib `types` module** when the worker is started as a script from
   that directory. The worker removes its own directory from `sys.path` before any import, and the runner starts it
   with `python -I`.
5. **sklearn DBSCAN at eps 0.95 m** (Mask3D's ScanNet setting) needs O(points x neighbours) memory per query. It is
   replaced by an exact equivalent for `min_samples=1` (connected components at eps; via Delaunay edges on an eps/10
   thinning grid); identical clusters to sklearn on 30 randomized tests (ARI 1.0, including flat inputs).

## The worker

`pcharness/segment/mask3d_worker.py` (env `pcharness-mask3d`, imports nothing from `pcharness`):

```bash
conda run -n pcharness-mask3d python -I pcharness/segment/mask3d_worker.py \
    --in scene.npz --out masks.npz --checkpoint scannet200_val [--score-min S] [--min-voxels V] [--nms-iou T] \
    [--max-masks 100] [--max-voxels 400000] [--tile-overlap 1.0] [--device cuda] [--seed 0]
```

Input: `xyz` float32[N,3] metres, `rgb` uint8[N,3], optional `scene_id`, `geometry_fingerprint` (copied to meta).
Output: `pch-mask3d/1`, `indices` = row indices into the input (the runner passes canonical-ID order, so they are
canonical IDs). Exit codes 0 ok, 2 bad input/arguments, 3 inference failure.

Preprocessing reproduces Mask3D's validation path (details in the worker docstring):

- colour `(rgb/255 - mean)/std` with each checkpoint's training statistics (ScanNet train; S3DIS leave-area-out,
  recomputed by [s3dis_color_stats.py](s3dis_color_stats.py));
- coordinates unchanged (no centring or axis change; Mask3D's validation path does not centre either, position
  encodings are min/max-normalised, ScanNet models were trained with random Z rotations);
- 2 cm voxels via `MinkowskiEngine.utils.sparse_quantize`; masks are mapped back to every input point;
- **no mesh segments** (voxel-level masks): runtime proposals may only use xyz and rgb, and ScanNet's segments
  come from the mesh. The ScanNet checkpoints were trained with segment pooling, so this costs some quality; the
  quality tables below measure the result;
- authors' test settings per checkpoint: queries, top-k, DBSCAN eps (ScanNet 0.95 m, S3DIS 0.6 m);
- one row per distinct mask (Mask3D emits a mask once per class in its top-k; we keep the best class);
- post-filter: `--score-min`, `--min-voxels`, `--nms-iou` with per-checkpoint defaults (see "Post-filter defaults"
  below), then the `--max-masks` (100) best. Masks may overlap; rows are not a partition of the scene.

**GPU memory**: about 11 KB per voxel (2.45 GiB peak at 221k voxels). Scenes above `--max-voxels` (400k, about
4.5 GiB) are split into overlapping XY tiles (median splits, 1 m overlap) and masks that agree on the overlap
(IoU >= 0.5 there) are merged; a CUDA OOM halves the budget and retries. Determinism: the same input gives the same
masks; scores can differ by about 1e-6 between runs (float atomics in MinkowskiEngine), and the cache pins one run.

### Runtime per scene (RTX 4090)

From 307 ScanNet and S3DIS scenes (`pcharness/eval/scripts/mask3d_precompute.py`, default settings). "worker s" is the
worker's own wall time (model load about 0.9 s, inference, post-processing, writing); the runner's total per scene
(`conda run` start-up, scene export, validation) was 3.9 s median, 26.4 s max.

| scenes | n | points median (max) | worker s median | p90 | max | inference s median | masks median (max) | tiled scenes |
|---|---|---|---|---|---|---|---|---|
| ScanNet val and train scenes [`scannet200_val`] | 35 | 161,973 (355,413) | 1.4 | 2.2 | 2.4 | 0.7 | 39 (100) | 0 |
| S3DIS Area 5 [`s3dis_area5`] | 68 | 226,218 (1,118,505) | 2.3 | 4.4 | 9.1 | 1.4 | 39 (100) | 10 |
| S3DIS Areas 1-4, 6 [`s3dis_area5`] | 204 | 197,242 (2,424,346) | 1.9 | 3.3 | 24.2 | 1.2 | 36 (100) | 20 |

Peak GPU memory: 0.8 GiB (scene0423_00), 2.5 GiB (220k voxels untiled), 4.1 GiB (Area_2/auditorium_2, 2.4 M points,
8 tiles).

## The harness side

`pcharness/segment/mask3d.py` (env `pcharness`, no torch): `available(ckpt)`, `lookup(scene, ckpt)` (cache only),
`ensure_masks(store_or_scene, ckpt)` (cache hit, or run the worker with a timeout, validate, cache atomically),
`load_masks(path)` (validated `MaskSet`), `write_masks(...)` (for fixtures and fakes), `plain_fingerprint(scene)`.
The cache key is the plain loaded scene's fingerprint.
`checkpoint_for(scene, policy)` picks the checkpoint per scene (policy `heldout_area`, the default: ScanNet ->
`scannet200_val`, S3DIS `Area_k` -> `s3dis_area{k}`, anything else unavailable; see [CHECKPOINTS.md](CHECKPOINTS.md)).
This module is the only mask-file reader: `mask3d_proposals.load_source` and the GUI replay
(`pcharness/segment/mask3d_runs.py`) read through it.

Fill the cache for benchmark scenes (same load options as benchmark episodes):

```bash
python pcharness/eval/scripts/mask3d_precompute.py --subset release_v1                  # every scan of the subset
python pcharness/eval/scripts/mask3d_precompute.py --scenes s3dis:Area_5/office_19     # explicit scenes
```

## Offline quality

Measured offline with the final worker, seed 0, on development data only (S3DIS Area 5 never touched); the
measurement script reads ground truth and is not part of this repository. Mask3D columns without "@default" score the raw ranked output (score >= 1e-4, no post-filter, up to
1000 masks: Mask3D's own evaluation protocol); "@default" applies the production post-filter and the 100-mask cap.

### (a) S3DIS rooms vs GT instances (10 seeded rooms from Areas 1-4, 6; class-agnostic; all 13 classes)

Rooms: Area_1/hallway_3, Area_2/auditorium_2 (2.4 M points, 366 instances), Area_2/hallway_4, Area_3/office_2,
Area_4/WC_1, Area_4/office_16, Area_6/hallway_5, Area_6/lounge_1, Area_6/office_2, Area_6/office_25. "Objects"
excludes ceiling, floor, wall, beam and column.

| method | AP@0.25 | AP@0.5 | recall@0.5 (all GT) | recall@0.5 (objects) | masks/room | @default: masks/room | precision@0.5 | recall@0.5 | AP@0.5 |
|---|---|---|---|---|---|---|---|---|---|
| Mask3D, checkpoint with the room's area held out (honest) | 0.890 | 0.832 | 0.889 | 0.877 | 199.6 | 47.2 | 0.770 | 0.848 | 0.817 |
| Mask3D `s3dis_area5` (trained on these rooms; optimistic) | 0.968 | 0.934 | 0.950 | 0.953 | 186.4 | 43.1 | 0.908 | 0.890 | 0.884 |
| ours `fine` (label-free) | 0.385 | 0.174 | 0.345 | 0.427 | 408.2 | — | — | — | — |
| ours `coarse` (label-free) | 0.204 | 0.132 | 0.474 | 0.610 | 513.8 | — | — | — | — |

Our proposals carry no confidence, so their AP ranks candidates in proposal order; recall@0.5 is the fair comparison:
Mask3D finds 85-89 % of GT instances as a single mask at IoU 0.5, our best scale 47 % (61 % of non-structural
objects). The 100-mask cap is what lowers "@default" recall (auditorium_2 alone has 366 instances).

### (b) ScanNet val: our ScanNet200 masks vs LEO's (10 scenes)

| scene | points | ours (raw / @default) | LEO rows (distinct) | LEO distinct matched@0.5 by raw | median best IoU | LEO score>=0.5 matched@0.5 by ours@default | ours@default matched by LEO | GT obj recall@0.5 ours@default / LEO |
|---|---|---|---|---|---|---|---|---|
| scene0011_00 | 237360 | 310 / 64 | 100 (70) | 0.50 | 0.50 | 0.60 (n=42) | 0.53 | 0.81 / 0.89 |
| scene0423_00 | 53074 | 24 / 5 | 60 (7) | 1.00 | 0.98 | 1.00 (n=5) | 1.00 | 1.00 / 1.00 |
| scene0580_00 | 158047 | 198 / 66 | 100 (67) | 0.42 | 0.44 | 0.72 (n=29) | 0.39 | 0.67 / 0.90 |
| scene0025_00 | 173392 | 244 / 67 | 100 (66) | 0.52 | 0.54 | 0.66 (n=41) | 0.45 | 0.66 / 0.76 |
| scene0196_00 | 146032 | 255 / 39 | 100 (64) | 0.86 | 0.81 | 0.91 (n=34) | 0.79 | 0.87 / 0.90 |
| scene0222_00 | 234831 | 268 / 100 | 100 (88) | 0.50 | 0.50 | 0.65 (n=54) | 0.42 | 0.57 / 0.69 |
| scene0549_00 | 161973 | 217 / 23 | 100 (44) | 0.77 | 0.73 | 1.00 (n=20) | 0.91 | 0.86 / 0.95 |
| scene0598_00 | 145562 | 198 / 56 | 100 (71) | 0.75 | 0.65 | 0.88 (n=42) | 0.73 | 0.74 / 0.84 |
| scene0647_00 | 196185 | 204 / 23 | 100 (38) | 0.66 | 0.65 | 0.76 (n=17) | 0.70 | 0.78 / 0.94 |
| scene0700_00 | 167755 | 221 / 49 | 100 (58) | 0.50 | 0.50 | 0.80 (n=30) | 0.51 | 0.63 / 0.63 |
| **mean** | | | | **0.65** | **0.63** | **0.80** | **0.64** | **0.76 / 0.85** |

Reading: LEO's confident masks (score >= 0.5) are reproduced at IoU >= 0.5 in 80 % of cases (scene0423_00: all, at
IoU 0.96-1.0). LEO's files repeat masks (100 rows, about 60 distinct) and keep scores down to 1e-4, so "all distinct"
agreement (0.65) includes its low-confidence tail. Against ScanNet GT objects, LEO's masks recall more (0.85 vs 0.76):
the expected cost of running the ScanNet200 checkpoint **without mesh segments** (it was trained with segment pooling,
which our raw-points rule forbids at runtime); LEO also keeps every mask while ours@default keeps 23-100 per scene.

## Post-filter defaults

Mask3D's raw output is mostly fragments (DBSCAN pieces of a query) and near-duplicates: on S3DIS rooms only 40 % of
raw masks match any GT instance at IoU 0.5, and raising the score threshold alone barely helps. The worker therefore
applies `score >= score_min`, `>= min_voxels` 2 cm voxels and greedy mask NMS (IoU >= `nms_iou` drops the lower-scored
mask), then keeps the 100 best. The defaults come from a sweep on **development data only** (S3DIS rooms of Areas
1-4 and 6 with held-out-area checkpoints; five ScanNet train scenes, therefore optimistic for `scannet200_val`);
ScanNet val and S3DIS Area 5 were not used.

| checkpoint | score_min | min_voxels | nms_iou |
|---|---|---|---|
| `scannet200_val`, `scannet_val` | 0.1 | 100 | 0.75 |
| `s3dis_area1..6` | 0.3 | 100 | 0.75 |

Key rows of the sweep (per-room means, before the 100-mask cap):

| data | min_voxels | nms_iou | score_min | masks/room | precision@0.5 | recall@0.5 | AP@0.5 |
|---|---|---|---|---|---|---|---|
| S3DIS Areas 1-4, 6, held-out-area ckpt | 0 | off | 1e-4 (raw) | 199.6 | 0.399 | 0.889 | 0.832 |
| S3DIS Areas 1-4, 6, held-out-area ckpt | 0 | off | 0.3 | 145.0 | 0.605 | 0.877 | 0.825 |
| S3DIS Areas 1-4, 6, held-out-area ckpt | **100** | **0.75** | **0.3** | 93.2 | 0.727 | 0.877 | 0.832 |
| S3DIS Areas 1-4, 6, held-out-area ckpt | 100 | 0.75 | 0.1 | 101.5 | 0.667 | 0.879 | 0.833 |
| ScanNet train scenes, `scannet200_val` | 0 | off | 1e-4 (raw) | 181.4 | 0.242 | 0.856 | 0.708 |
| ScanNet train scenes, `scannet200_val` | **100** | **0.75** | **0.1** | 26.4 | 0.556 | 0.831 | 0.729 |
| ScanNet train scenes, `scannet200_val` | 100 | 0.75 | 0.3 | 20.2 | 0.662 | 0.775 | 0.699 |
| ScanNet train scenes, `scannet200_val` | 100 | 0.5 | 0.3 | 19.6 | 0.669 | 0.759 | 0.684 |

`min_voxels=100` (about 0.04 m^2 of surface) removes most fragments at no recall cost; NMS at 0.75 removes only
near-duplicates (0.5 starts to cost recall on ScanNet); ScanNet200 spreads probability over 200 classes, so its scores
run lower and 0.3 would cost 6 points of recall there. `meta.score_min` in each file is the threshold that was
applied (every stored mask has `score >= score_min`); `meta.config` records `min_voxels`, `nms_iou` and the rest.
