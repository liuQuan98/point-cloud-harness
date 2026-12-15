# Data: downloads and folder layout

No dataset ships with this repository. The synthetic scenes (`synthetic:boxes3`, `synthetic:table_chairs`, ...) and
the synthetic sample need nothing. Everything else comes from each dataset's own download page, under its own terms
of use: ScanNet for scenes, and the benchmark releases for questions and annotations.

| you want to | you need |
|---|---|
| run the synthetic sample, try the GUI | nothing |
| replay the shipped ScanNet samples, run the agent on ScanNet scenes | [ScanNet](#scannet) |
| run and grade benchmarks | ScanNet and the benchmark files below |
| S3DIS or Structured3D scenes (optional) | [S3DIS / Structured3D](#s3dis-and-structured3d-optional) |

## Telling the harness where the data is

Paths go into `configs/data.local.yaml` (gitignored), which has the same layout as the template
[configs/data.yaml](../configs/data.yaml) and is merged over it key by key. Another file can be named with
`$PCH_DATA_LOCAL`. Relative paths resolve against the repository root, so the template's defaults (`data/...`) work
if you put everything under `data/` (also gitignored).

```yaml
# configs/data.local.yaml
profile: mine
mine:
  scannet_scans: /data/ScanNet/scans
  scannet_labelmap: /data/ScanNet/scannetv2-labels.combined.tsv
  scanqa: /data/ScanQA
  sqa3d_original: /data/SQA3D/sqa_task/balanced
  # ... one line per key below that you have
```

Several machines or layouts can live side by side as profiles: the top-level `profile:` key picks one, and
`$PCH_DATA_PROFILE` (or `--profile` of the benchmark tools) overrides it. Check the setup with `pch scenes --dataset scannet` (lists the scans it finds) and
`python -m pcharness.eval.bench.loaders --write-gt outputs/gt` (reads the benchmark files and prints each item
count; add `--bench scanqa,pope` to check only the benchmarks you have).

| key | dataset | what the folder (or file) must hold |
|---|---|---|
| `scannet_scans` | ScanNet v2 | `<scan>/<scan>_vh_clean_2.ply`, `<scan>.txt`, `<scan>.aggregation.json`, `<scan>_vh_clean_2.0.010000.segs.json` |
| `scannet_labelmap` | ScanNet v2 (optional) | the file `scannetv2-labels.combined.tsv` |
| `scanqa` | ScanQA | `ScanQA_v1.0_val.json` |
| `sqa3d_original` | SQA3D | `v1_balanced_questions_test_scannetv2.json`, `v1_balanced_sqa_annotations_test_scannetv2.json` |
| `real3dqa` | Real-3DQA | `data/test/debiased_test.jsonl` (the dataset root) |
| `scanreqa` | ScanReQA | `Rel_SpatialQA.json`, `Abs_SpatialQA.json` |
| `pope3d` | 3D-POPE | the file `scannet_scannet200.zip`, or a folder holding it or its extracted `*_template_1.json` |
| `msqa` | MSQA | `situated_qa_test_pure_txt.json` |
| `scanrefer` | ScanRefer | `ScanRefer_filtered_val.json` |
| `multi3drefer` | Multi3DRefer | `multi3drefer_val.json` |
| `scan2cap_mask3d` | Scan2Cap (Mask3D items) | `scan2cap_mask3d_val.json`, `scan2cap_val_corpus.json`, `mask3d_inst_seg/<scan>.pt` |
| `s3dis` | S3DIS (optional) | `Area_k/<room>/{coord,color}.npy` |
| `structured3d` | Structured3D (optional) | `{train,val,test}/scene_xxxxx/room_yyy/{coord,color}.npy` |

## ScanNet

Download: <http://www.scan-net.org/>. Access needs the ScanNet terms of use form; you then get a download script.

- **Scans** (`scannet_scans`): the `scans/` folder of ScanNet v2. Per scan the harness reads
  `<scan>_vh_clean_2.ply` (the points: every vertex, with colour), `<scan>.txt` (the `axisAlignment` matrix) and, on
  the evaluator side only, `<scan>.aggregation.json` and `<scan>_vh_clean_2.0.010000.segs.json` (object ids for
  grounding boxes and the 3D-POPE label check). The download script's file types for these: `_vh_clean_2.ply`,
  `.txt`, `.aggregation.json`, `_vh_clean_2.0.010000.segs.json`.
- **Label map** (`scannet_labelmap`, optional): `scannetv2-labels.combined.tsv`, from the same download. Its path is
  recorded with each loaded scene for evaluator-side tools; no shipped benchmark needs it.

Scenes load as all mesh vertices in the axis-aligned frame (`axisAlignment` applied, +Z up, floor near z = 0), with
no voxelisation. Benchmark episodes show the agent a neutral scene id (`scannet_neutral:scene-<10 hex>`) instead of
the scan name. The shipped samples name the scan they need in their `sample.json`. Replay checks that your copy
matches the recording and names the scan if it is missing.

## Benchmarks

Each benchmark's original release, read as published. Two corrections ship with the evaluator and are applied at
load time ([BENCHMARKS.md](BENCHMARKS.md#shipped-fixes)); the downloaded files are never modified.

### ScanQA

Release: <https://github.com/ATR-DBI/ScanQA> (download instructions in its `docs/dataset.md`). Key `scanqa`: the
folder with `ScanQA_v1.0_val.json`. Items: the validation questions.

### SQA3D

Release: <https://github.com/SilongYong/SQA3D> (dataset section; the `sqa_task` data). Key `sqa3d_original`: the
folder `sqa_task/balanced` with `v1_balanced_questions_test_scannetv2.json` and
`v1_balanced_sqa_annotations_test_scannetv2.json`. Items: the test questions, each with its situation text and
observer pose.

### Real-3DQA

Release: <https://huggingface.co/datasets/Oliver-Ma/Real-3DQA>. Key `real3dqa`: the dataset root, containing
`data/test/debiased_test.jsonl`. Items: the debiased test set.

### ScanReQA (RelSpatialQA, AbsSpatialQA)

Release: <https://huggingface.co/datasets/EmbodiedCity/ScanReQA> (folder `datasets/`). Key `scanreqa`: the folder
with `Rel_SpatialQA.json` and `Abs_SpatialQA.json`. RelSpatialQA is scored per group of related questions;
AbsSpatialQA is multiple choice over four coordinates. The RelSpatialQA fix checks the file's sha256 before applying.

### 3D-POPE

Project page: <https://3d-grand.github.io/> (the "3D-POPE Data" link, a Dropbox folder `3d-pope`). Download its
subfolder `scannet_scannet200` (Dropbox serves it as `scannet_scannet200.zip`); the `scannet_nyu40` subfolder is not
used. Key `pope3d`: `scannet_scannet200.zip`, or a folder holding it or its extracted `*_template_1.json` files (the
random, popular and adversarial question sets; templates 2-4 are not used).
The related 3D-GRAND training data is a separate, gated release on Hugging Face
(<https://huggingface.co/datasets/sled-umich/3D-GRAND>) and is not needed here.

### MSQA

Project page: <https://msr3d.github.io/>; code and evaluator: <https://github.com/MSR3D/MSR3D>. The pure-text test
file used here, `situated_qa_test_pure_txt.json`, is distributed with the SceneCOT release:
<https://huggingface.co/datasets/EricLHK/SceneCOT/tree/main/scenecot_cot_data/MSQA>
(code: <https://github.com/SceneCOT/scenecot>). Key `msqa`: the folder with that file (826 test items). The loader
orders them with a fixed seed; item ids are the file's own `index` values.

### ScanRefer

Release: <https://github.com/daveredrum/ScanRefer> (the dataset is shared after a request form). Key `scanrefer`:
the folder with `ScanRefer_filtered_val.json`.

### Multi3DRefer

Release: <https://github.com/3dlg-hcvc/M3DRef-CLIP> (dataset section). Key `multi3drefer`: the folder with
`multi3drefer_val.json`.

### Scan2Cap (Mask3D items)

Scan2Cap items here are the ScanRefer validation objects matched to Mask3D proposals, as prepared by 3D-LLaVA for
its evaluation (<https://github.com/djiajunustc/3D-LLaVA>, data preparation). The files are in `eval_info.zip` of
<https://huggingface.co/datasets/djiajunustc/3D-LLaVA-Data>. Key `scan2cap_mask3d`: the extracted folder
`eval_info/densecap_scanrefer`, holding `scan2cap_mask3d_val.json`, `scan2cap_val_corpus.json` and
`mask3d_inst_seg/<scan>.pt`. The agent is shown the matched proposal as the object to describe.

## S3DIS and Structured3D (optional)

Only for trying the GUI and the label-free proposals on other indoor scenes; no benchmark uses them. Both are read in
the preprocessed `.npy` form of [Pointcept](https://github.com/Pointcept/Pointcept) (metres, +Z up):

- **S3DIS** (key `s3dis`): `Area_k/<room>/coord.npy`, `color.npy`; scene ids `s3dis:Area_5/office_19`. Loaded
  with 2 cm voxels by default (`--voxel` changes it). Original dataset: Stanford 2D-3D-Semantics.
- **Structured3D** (key `structured3d`): `{train,val,test}/scene_xxxxx/room_yyy/coord.npy`, `color.npy`; scene ids
  `structured3d:val/scene_03000/room_171`. Original dataset: <https://structured3d-dataset.org/>.

Label files next to them (`segment.npy`, `instance.npy`) are never loaded by the harness.

## Mask3D masks

Mask3D candidates are computed by the harness itself from each scene's points (no dataset segments) and cached under
`outputs/cache/mask3d/`. Checkpoints come from the Mask3D authors: [envs/mask3d/README.md](../envs/mask3d/README.md),
[envs/mask3d/CHECKPOINTS.md](../envs/mask3d/CHECKPOINTS.md).
