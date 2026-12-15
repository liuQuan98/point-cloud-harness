# Results: the `release_v1` subset

The full report behind the [README results](../README.md#results), as written by the grader
(`python -m pcharness.eval.bench.grade ... --subset release_v1`), lightly formatted.

- **Items:** subset `release_v1`, 993 items: about 100 per benchmark (RelSpatialQA: 93 items in 31 groups), spread
  over the scenes of each benchmark's evaluation split. **These are subsets, not full splits.**
- **Agent:** model `gpt-6-astra`, zero-shot, reasoning effort medium; track T1, edits off, Mask3D candidates with
  their predicted class names (`--proposal-mask3d labels`, the harness's own Mask3D masks); at most 10 model requests
  per item, up to 4 actions per request; a four-view overview as the first image.
- **Ground truth:** read from the original benchmark downloads ([DATA.md](DATA.md)), with the two
  [shipped fixes](BENCHMARKS.md#shipped-fixes).
- **CIs:** 95% percentile bootstrap over base scenes (`sceneXXXX`), 10,000 resamples, seed 0. Values x100.
- **MSQA judge:** MSQA's GPT-score prompt (sha256 prefix `748e46cce4b8`), judge `openai/gpt-oss-20b` served
  locally, temperature 0, one request at a time.
- **Caption metrics:** pycocoevalcap 1.2 (PTB tokenizer, Java).
- Metric definitions and sources: [BENCHMARKS.md](BENCHMARKS.md#metrics-and-their-sources). "units" is the number of
  scored units (items, or RelSpatialQA groups).

- **Predictions:** every item's prediction is in [results/release_v1/](../results/release_v1/README.md),
  with the MSQA judge scores; regrading them reproduces this report exactly.

All numbers here come from `gpt-6-astra`. GPT-6.3 Astra on the same items: [MODEL_COMPARISON.md](MODEL_COMPARISON.md).
GPT-6.2 was released in between and was not tested.

## Scores

| bench | metric | value | 95% CI | units | items | scenes | note |
|---|---|---:|---|---:|---:|---:|---|
| ScanQA | **EM@1** | 29.0 | [20.0, 38.6] | 100 | 100 | 71 |  |
| ScanQA | EM-R@1 | 47.0 | [37.1, 57.4] | 100 | 100 | 71 |  |
| ScanQA | BLEU-1 | 39.5 | [32.0, 47.6] | 100 | 100 | 71 |  |
| ScanQA | BLEU-2 | 19.2 | [11.7, 27.2] | 100 | 100 | 71 |  |
| ScanQA | BLEU-3 | 12.1 | [0.0, 19.6] | 100 | 100 | 71 |  |
| ScanQA | BLEU-4 | 0.0 | [0.0, 0.0] | 100 | 100 | 71 |  |
| ScanQA | ROUGE-L | 45.8 | [38.0, 54.2] | 100 | 100 | 71 |  |
| ScanQA | METEOR | 18.5 |  | 100 | 100 | 71 | corpus METEOR (from aggregate statistics): no CI |
| ScanQA | CIDEr | 87.1 | [66.4, 110.0] | 100 | 100 | 71 | subset CIDEr: IDF from the scored items, not comparable with full-split CIDEr |
| Scan2Cap | **CIDEr@0.5** | 24.8 | [20.1, 29.0] | 100 | 100 | 100 | subset CIDEr: IDF from the scored items, not comparable with full-split CIDEr |
| Scan2Cap | BLEU-4@0.5 | 14.8 | [13.4, 16.3] | 100 | 100 | 100 |  |
| Scan2Cap | METEOR@0.5 | 25.8 |  | 100 | 100 | 100 | corpus METEOR (from aggregate statistics): no CI |
| Scan2Cap | ROUGE-L@0.5 | 45.3 | [43.8, 47.0] | 100 | 100 | 100 |  |
| SQA3D | **EM@1** | 51.0 | [40.4, 61.2] | 100 | 100 | 67 |  |
| SQA3D | EM-R@1 | 67.0 | [57.1, 76.5] | 100 | 100 | 67 |  |
| Real-3DQA | **EM** | 38.0 | [29.0, 46.9] | 100 | 100 | 67 |  |
| Real-3DQA | EM-R | 58.0 | [47.3, 68.4] | 100 | 100 | 67 |  |
| MSQA | **GPT-score** | 55.2 | [45.8, 64.7] | 100 | 100 | 67 | MSQA GPT-score prompt (sha256 748e46cce4b8), judge openai/gpt-oss-20b on a local server, T=0, 1 concurrent request(s) |
| MSQA | EM-R | 38.0 | [28.1, 48.1] | 100 | 100 | 67 |  |
| MSQA | EM | 18.0 | [9.5, 27.7] | 100 | 100 | 67 |  |
| RelSpatialQA | **acc** | 3.2 | [0.0, 9.7] | 31 groups | 93 | 31 | group accuracy: every question of the group EM-R correct |
| RelSpatialQA | EM-R | 39.8 | [30.8, 47.6] | 93 | 93 | 31 |  |
| RelSpatialQA | EM | 26.9 | [18.1, 35.7] | 93 | 93 | 31 |  |
| AbsSpatialQA | **acc** | 89.0 | [82.8, 94.7] | 100 | 100 | 71 |  |
| AbsSpatialQA | EM-R | 89.0 | [82.8, 94.7] | 100 | 100 | 71 |  |
| AbsSpatialQA | EM | 89.0 | [82.8, 94.7] | 100 | 100 | 71 |  |
| 3D-POPE | **accuracy** | 72.0 | [62.2, 80.8] | 100 | 100 | 79 |  |
| 3D-POPE | precision | 65.8 | [54.3, 76.7] | 100 | 100 | 79 |  |
| 3D-POPE | recall | 94.1 | [86.4, 100.0] | 100 | 100 | 79 |  |
| 3D-POPE | F1 | 77.4 | [67.9, 85.3] | 100 | 100 | 79 |  |
| 3D-POPE | yes-ratio | 73.0 | [63.9, 81.4] | 100 | 100 | 79 |  |
| 3D-POPE | accuracy (clean) | 76.3 | [67.4, 84.7] | 93 | 100 | 79 | without label_suspect items |
| 3D-POPE | precision (clean) | 71.6 | [60.6, 82.0] | 93 | 100 | 79 |  |
| 3D-POPE | recall (clean) | 94.1 | [86.4, 100.0] | 93 | 100 | 79 |  |
| 3D-POPE | F1 (clean) | 81.4 | [72.7, 88.4] | 93 | 100 | 79 |  |
| 3D-POPE | yes-ratio (clean) | 72.0 | [62.2, 81.2] | 93 | 100 | 79 |  |
| ScanRefer | **Acc@0.25** | 54.0 | [44.0, 64.0] | 100 | 100 | 100 |  |
| ScanRefer | Acc@0.5 | 35.0 | [26.0, 44.0] | 100 | 100 | 100 |  |
| Multi3DRefer | **F1@0.25** | 55.2 | [45.9, 64.2] | 100 | 100 | 71 |  |
| Multi3DRefer | F1@0.5 | 43.2 | [33.8, 52.6] | 100 | 100 | 71 |  |

## 3D-POPE confusion (yes = positive)

| subset | n | TP | FP | TN | FN | accuracy | precision | recall | F1 | yes-ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 100 | 48 | 25 | 24 | 3 | 72.0 | 65.8 | 94.1 | 77.4 | 73.0 |
| without label_suspect | 93 | 48 | 19 | 23 | 3 | 76.3 | 71.6 | 94.1 | 81.4 | 72.0 |
| random | 34 | 13 | 7 | 12 | 2 | 73.5 | 65.0 | 86.7 | 74.3 | 58.8 |
| popular | 33 | 18 | 8 | 6 | 1 | 72.7 | 69.2 | 94.7 | 80.0 | 78.8 |
| adversarial | 33 | 17 | 10 | 6 | 0 | 69.7 | 63.0 | 100.0 | 77.3 | 81.8 |

## Multi3DRefer by eval_type

| eval_type | n | F1@0.25 | F1@0.5 |
|---|---:|---:|---:|
| zt_w_d | 20 | 30.0 | 30.0 |
| zt_wo_d | 20 | 55.0 | 55.0 |
| st_w_d | 20 | 70.0 | 50.0 |
| st_wo_d | 20 | 75.0 | 50.0 |
| mt | 20 | 45.8 | 30.8 |

## Counts and notes

- ScanQA: n_missing_pred 0, n_empty_pred 0
- Scan2Cap: n_missing_pred 0, n_empty_pred 0, n_iou_ge_0.5 100, n_unasked_corpus_objects 0; subset: corpus objects without an item are left out
- SQA3D: n_missing_pred 0, n_empty_pred 0
- Real-3DQA: n_missing_pred 0, n_empty_pred 0
- MSQA: n_missing_pred 0, n_empty_pred 0, n_judge_unscored 0, n_judge_out_of_range 0
- RelSpatialQA: n_missing_pred 0, n_empty_pred 0, n_groups 31
- AbsSpatialQA: n_missing_pred 0, n_empty_pred 0
- 3D-POPE: n_missing_pred 0, n_empty_pred 0, n_label_suspect 7
- ScanRefer: n_missing_pred 0, n_empty_pred 1, n_out_of_range_indices 0, n_gt_object_not_found 0
- Multi3DRefer: n_missing_pred 0, n_pred_with_point_groups 100, n_out_of_range_indices 0, n_gt_object_not_found 0, n_pred_boxes_0 17, n_pred_boxes_1 77, n_pred_boxes_2 5, n_pred_boxes_3 1

## Metric sources

- ScanQA: ScanQA `scripts/score.py` (github.com/ATR-DBI/ScanQA); answer normalisation and EM-R of SQA3D/LEO
- Scan2Cap: Chat-Scene `utils/eval.py` `calc_scan2cap_score` (github.com/ZzZZCHS/Chat-Scene)
- SQA3D: SQA3D `LLM/eval_sqa3d_llm.py` (github.com/SilongYong/SQA3D); EM-R of LEO `evaluator/sqa3d_eval.py`
- Real-3DQA: Real-3DQA `evaluate_debiased_exact_match.py` (github.com/xianzhengma/Real-3DQA)
- MSQA: MSQA `evaluator/evaluate_msqa.py`, `evaluator/utils.py` (github.com/MSR3D/MSR3D); judge prompt: arXiv 2409.02389, Appendix B.1.1
- RelSpatialQA: ScanReQA `evaluate/em_acc_recall.py` (github.com/EmbodiedCity/ScanReQA.code)
- AbsSpatialQA: ScanReQA `evaluate/em_acc_recall.py` (github.com/EmbodiedCity/ScanReQA.code)
- 3D-POPE: POPE `evaluate.py` (github.com/RUCAIBox/POPE), as used by 3D-POPE (github.com/sled-group/3D-GRAND)
- ScanRefer: ScanRefer `lib/eval_helper.py` (github.com/daveredrum/ScanRefer)
- Multi3DRefer: Multi3DRefer `m3drefclip/evaluation/multi3drefer_evaluator.py` (github.com/3dlg-hcvc/multi3drefer)

CIDEr's IDF comes from the scored items: CIDEr of a subset is not comparable with full-split CIDEr.
