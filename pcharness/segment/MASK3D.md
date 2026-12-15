# Mask3D proposals: what the model was trained on, and where it overlaps our evaluation

Companion to [TUNING.md](TUNING.md), which covers the label-free proposals (`planes`, `fine`, `coarse`). This file
covers the learned proposal scale `candidate.propose scale:"mask3d"`. Sources:
[envs/mask3d/CHECKPOINTS.md](../../envs/mask3d/CHECKPOINTS.md) (checkpoints, hashes, training splits) and
[envs/mask3d/README.md](../../envs/mask3d/README.md) (worker, cache, offline quality check).

## What Mask3D is

Mask3D (Schult et al., ICRA 2023; code MIT, commit `11bd5ff`) is a 3D instance-segmentation network: a sparse
convolutional backbone and a transformer decoder whose queries each predict one instance mask and a class. **It is
supervised.** Every checkpoint was trained on the ground-truth instance and semantic labels of its training scans.
Its masks are therefore not label-free like `planes`, `fine` and `coarse`. They carry knowledge of what counts as
an object in the training datasets.

At run time it reads only point positions and colours (`xyz`, `rgb`), like every proposal source. It never gets
dataset labels, ScanNet mesh segments or annotations (the no-segmentation-input rule). It runs offline, in its own
conda env (`pcharness-mask3d`), through `pcharness/segment/mask3d_worker.py`. Its masks are cached per checkpoint
and plain-scene fingerprint, and the agent only sees cached masks.

## Checkpoints and their training data

| checkpoint | trained on | model selection and test settings (authors) | used for |
|---|---|---|---|
| `scannet200_val` | ScanNet v2 **train** (1201 scenes), ScanNet200 labels, with mesh segments | ScanNet **val** | every ScanNet scene |
| `s3dis_area1` | S3DIS Areas 2-6, from scratch, 13 classes | Area 1 | S3DIS Area 1 rooms |
| `s3dis_area2` | S3DIS Areas 1, 3-6 | Area 2 | S3DIS Area 2 rooms |
| `s3dis_area3` | S3DIS Areas 1, 2, 4-6 | Area 3 | S3DIS Area 3 rooms |
| `s3dis_area4` | S3DIS Areas 1-3, 5, 6 | Area 4 | S3DIS Area 4 rooms |
| `s3dis_area5` | S3DIS Areas 1-4, 6 | Area 5 | S3DIS Area 5 rooms (held-out split, calibration `office_19`) |
| `s3dis_area6` | S3DIS Areas 1-5 | Area 6 | S3DIS Area 6 rooms |
| `scannet_val` | ScanNet v2 train, 20-class labels | ScanNet val | not used (downloaded, runs) |

The S3DIS checkpoints are the authors' `from_scratch` variants, so no ScanNet data enters them. The `*_benchmark`
ScanNet checkpoints (trained on train + val) are deliberately not used. No checkpoint was trained on Structured3D.

## Checkpoint policy `heldout_area` (default)

Each scene uses the checkpoint that never saw it in training (`pcharness.segment.mask3d.checkpoint_for`):

- ScanNet -> `scannet200_val`;
- S3DIS `Area_k/*` -> `s3dis_area{k}` (trained on the other five areas);
- anything else (Structured3D, synthetic fixtures) -> no checkpoint: the scale is unavailable (`PRECONDITION_FAILED`)
  and the benchmark runner refuses to plan a Mask3D condition on such a scene.

`--checkpoint ID` (`pcharness/eval/scripts/mask3d_precompute.py`) forces one checkpoint for every scene. Each run
records the policy and the resolved checkpoint in `run.json` `config.mask3d` (`checkpoint_policy`, `checkpoint_id`).

History: in an earlier version, every S3DIS room was cached under `s3dis_area5`, which was trained on the dev rooms
(Areas 1-4, 6), so dev numbers would have been inflated. All 204 dev rooms are now cached with their held-out-area
checkpoint. The old `s3dis_area5` entries for dev rooms stay in the cache, but the policy no longer reads them.

## Overlap with our evaluation

- **S3DIS held-out (Area 5):** not in `s3dis_area5`'s training data. However, Area 5 was the authors' validation area
  for that checkpoint (model selection) and the S3DIS test settings were chosen on it.
- **S3DIS dev rooms (Areas 1-4, 6):** not in their checkpoint's training data under the policy. The same
  model-selection overlap applies: `s3dis_area{k}` was selected on Area k.
- **ScanNet val scenes (the scenes of every shipped benchmark):** not in `scannet200_val`'s training data. However,
  the authors selected the checkpoint and tuned the test settings (queries, top-k, DBSCAN eps) on ScanNet val. This is
  the "checkpoint selection on val" overlap.
- **ScanNet dev scenes** (`scene0107_00`, `scene0129_00`, `scene0154_00`, `scene0263_00`, `scene0511_00`) are ScanNet
  **train** scenes, so `scannet200_val` was trained on them and its masks there are optimistic. No ScanNet
  checkpoint without them exists among the official ones.
- **Post-filter defaults** (`score_min`, `min_voxels`, `nms_iou`; envs/mask3d/README.md, "Post-filter defaults") were chosen on dev data
  only: S3DIS dev rooms with held-out-area checkpoints, and the ScanNet dev scenes. ScanNet val and S3DIS Area 5 were
  not used.
- **Colour normalisation** uses each checkpoint's training-set colour statistics. These are input statistics, not
  labels.
- **Dataset style:** even where a scene is unseen, every checkpoint learned its dataset's object vocabulary and capture
  style from labels. Mask3D results are therefore not comparable with label-free methods without this caveat.

## Deviation: no mesh segments on ScanNet

The ScanNet checkpoints were trained with segment pooling over ScanNet's mesh over-segmentation. We run them at voxel
level (2 cm) **without mesh segments**, because ScanNet's segments are a dataset product, which the raw-points rule
forbids at run time. This costs some quality. The offline quality check (envs/mask3d/README.md,
"Offline quality" (b); 10 ScanNet val scenes, our `scannet200_val`
masks vs the LEO masks, which were made with segments) measured:

| measure | value |
|---|---|
| LEO's confident masks (score >= 0.5) reproduced by ours at IoU >= 0.5 | 0.80 (mean over 10 scenes) |
| our post-filtered masks matched by a LEO mask at IoU >= 0.5 | 0.64 |
| all distinct LEO masks matched by our raw output at IoU >= 0.5 | 0.65 (median best IoU 0.63) |
| ScanNet GT objects recalled at IoU >= 0.5: ours (post-filtered) / LEO | 0.76 / 0.85 |

S3DIS has no mesh segments, and the checkpoints were trained without them, so S3DIS is unaffected. Offline quality (a), 10
S3DIS dev rooms, class-agnostic: with the held-out-area checkpoint, AP@0.5 is 0.832 and recall@0.5 is 0.889 (0.848
after the production post-filter). With `s3dis_area5`, which was trained on those rooms, they would be 0.934 and
0.950: the inflation the policy removes. Our label-free `fine` and `coarse` scales recall 0.345 and 0.474 there.

## LEO masks: install cross-check only

LEO's released Mask3D masks for ScanNet were used only offline, in the offline quality check (b), to check that our install and
preprocessing reproduce Mask3D's output. They are never read at run time, never shown to the agent, and never shipped in
packs.

## Conditions

| baseline | Mask3D | what the agent sees |
|---|---|---|
| `full_t1` | off | nothing (unchanged VLM-only baseline) |
| `full_t1_m3d` | masks only | masks and scores |
| `full_t1_m3d_labels` | masks plus labels | masks, scores and the predicted class names (model output, not GT) |

The masks are identical in both Mask3D conditions. Only the predicted class names differ, so the pair is an ablation.
In the masks-only condition no class name appears anywhere the agent can see, nor in the run's events or `run.json`.

## Reporting rule

Mask3D results are a separately labelled condition. They are **never mixed into the VLM-only tables**: Mask3D rows
are reported next to them, with this disclosure. Each run records its checkpoint, so tables can be split by checkpoint
and by overlap kind (held-out scene vs training scene, as for the ScanNet dev scenes).

## Machines without Mask3D

A machine that only replays runs never runs Mask3D. The GUI replay and `pch replay` show proposal sets from the run's
own `artifacts/ps_<n>.npz`. The GUI reports whether the mask file is on the machine, and works without it.
