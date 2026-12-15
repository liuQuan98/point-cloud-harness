# Mask3D checkpoints

Official checkpoints of Mask3D (Schult et al., ICRA 2023; code MIT-licensed, commit
`11bd5ff94477ff7194e9a7c52e9fae54d73ac3b5`), downloaded by `envs/mask3d/fetch.sh` into `outputs/models/mask3d/`
(gitignored, never committed). Each file is a PyTorch Lightning checkpoint holding only `state_dict` (no pickled
config), about 159 MB. The worker loads it strictly into the authors' model config (`conf/model/mask3d.yaml`).

| id (cache dir) | file | source URL | sha256 | trained on | model selection (authors) | test settings (authors' scripts) |
|---|---|---|---|---|---|---|
| `scannet200_val` | `scannet200_val.ckpt` | https://omnomnom.vision.rwth-aachen.de/data/mask3d/checkpoints/scannet200/scannet200_val.ckpt | `6a0c4347616a27348bed32ff1ae225cab0087e0a0148f36d1023ca2d46f82534` | ScanNet v2 **train** (1201 scenes), ScanNet200 labels, with ScanNet mesh segments | ScanNet **val** | 150 queries, top-k 750, DBSCAN eps 0.95 m |
| `scannet_val` | `scannet_val.ckpt` | https://omnomnom.vision.rwth-aachen.de/data/mask3d/checkpoints/scannet/scannet_val.ckpt | `8cfbe6331479635e05fde73613b413898c392b1ef3cbfdcf9f916bc8490d3822` | ScanNet v2 **train**, 20-class benchmark labels (18 instance classes), with mesh segments | ScanNet **val** | 150 queries, top-k 500, DBSCAN eps 0.95 m |
| `s3dis_area5` | `s3dis_area5.ckpt` | https://omnomnom.vision.rwth-aachen.de/data/mask3d/checkpoints/s3dis/from_scratch/area5_from_scratch.ckpt | `2ea1423a22586d9d631b3d6d960e1a80bda634d32cf5423bc3dfe58af37e0e19` | S3DIS **Areas 1, 2, 3, 4, 6** from scratch (no ScanNet pretraining), 13 classes, no segments | S3DIS **Area 5** | 100 queries, all queries, DBSCAN eps 0.6 m |
| `s3dis_area1` | `s3dis_area1.ckpt` | .../s3dis/from_scratch/area1_from_scratch.ckpt | `1c4fd69821feb3edbd382928bd4130bea7dde20b6bbf473da537a321c3d807a9` | S3DIS Areas 2-6 | Area 1 | as `s3dis_area5` |
| `s3dis_area2` | `s3dis_area2.ckpt` | .../s3dis/from_scratch/area2_from_scratch.ckpt | `1823cf73a2cc2a720c2d74bbf92ba09f67b5ac94c0451a8d3fed355bf29a450c` | S3DIS Areas 1, 3-6 | Area 2 | as `s3dis_area5` |
| `s3dis_area3` | `s3dis_area3.ckpt` | .../s3dis/from_scratch/area3_from_scratch.ckpt | `0a87efb581ca11bc6c5eb67ec0a6461c15f48e7a21148f1c81a5431229b9296c` | S3DIS Areas 1, 2, 4-6 | Area 3 | as `s3dis_area5` |
| `s3dis_area4` | `s3dis_area4.ckpt` | .../s3dis/from_scratch/area4_from_scratch.ckpt | `e00d28d19c211af9df08d064e15f9b6aedcb57566637ba741aa5b0461fd26763` | S3DIS Areas 1-3, 5, 6 | Area 4 | as `s3dis_area5` |
| `s3dis_area6` | `s3dis_area6.ckpt` | .../s3dis/from_scratch/area6_from_scratch.ckpt | `3a2ab497b9b0fcdf7cf14e3345759d30b1a44f2f19b6daf07c511e0bc3d04748` | S3DIS Areas 1-5 | Area 6 | as `s3dis_area5` |

(`...` = `https://omnomnom.vision.rwth-aachen.de/data/mask3d/checkpoints`.) The training split of the S3DIS
checkpoints follows from Mask3D's dataset code: `general.area=k` trains on `train_Area_k_database.yaml` (the other
five areas) and validates on `Area_k`.

## Which checkpoint where

Policy `heldout_area` (the default; `pcharness.segment.mask3d.checkpoint_for`): every scene uses the checkpoint that
never saw it in training.

- **ScanNet scenes: `scannet200_val`.** It is the one that matches LEO's masks (LEO's paper: Mask3D trained on
  ScanNet200; its label ids are ScanNet200 raw ids) and it was trained on ScanNet train only, so ScanNet **val**
  scenes (the benchmark scenes) are not training data. The `*_benchmark` checkpoints (train + val) are deliberately not used.
- **S3DIS `Area_k` rooms: `s3dis_area{k}`**, trained on the other five areas. Area 5 gets `s3dis_area5`, trained on Areas 1-4 and 6; a room of Area 3
  gets `s3dis_area3`, and so on. The `from_scratch` variants are used so that no ScanNet data enters the S3DIS models (the
  authors' `scannet_pretrained` variant was pre-trained on ScanNet and fine-tuned on S3DIS).
- **Anything else** (Structured3D, synthetic fixtures): no checkpoint; the `mask3d` scale is unavailable there.
- `--checkpoint ID` (`pcharness/eval/scripts/mask3d_precompute.py`) forces one checkpoint for every scene. Each run
  records the resolved checkpoint in `run.json` `config.mask3d.checkpoint_id`.
- `scannet_val` (20 classes) is downloaded and runs, but is not used: `scannet200_val` covers more categories and
  matches LEO.

## Overlap with the evaluation data (disclosure)

- **ScanNet val scenes** (the benchmark scenes): not in `scannet200_val`'s training data, but the authors selected
  the checkpoint and tuned the test-time settings (queries, top-k, DBSCAN eps) on ScanNet val ("checkpoint selection
  on val").
- **ScanNet train scenes**: `scannet200_val` was trained on them, so its masks there are optimistic.
- **S3DIS Area 5**: not in `s3dis_area5`'s training data, but Area 5 was the authors' validation area for that
  checkpoint (model selection) and the S3DIS test settings were chosen on it. The same overlap kind as ScanNet val.
- **S3DIS Areas 1-4, 6**: under `heldout_area` each room uses `s3dis_area{k}`, which never saw it; Area k was that
  checkpoint's validation area (the same model-selection overlap as Area 5). They are `s3dis_area5`'s training data,
  so masks from that checkpoint would be optimistic there (the quality tables in README.md report both).
- Colour normalisation: the worker uses the training-set colour statistics of each checkpoint (ScanNet train; S3DIS
  leave-area-out, recomputed by `envs/mask3d/s3dis_color_stats.py` because the preprocessed yaml files are not
  distributed). These are input statistics, not labels.
- Structured3D: no checkpoint was trained on it; none is assigned by default.
