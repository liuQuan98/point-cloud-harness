# Benchmark report

- System: gpt-6.3-astra, track T1 with Mask3D candidates and labels, at most 10 model requests per item
- Items: subset release_v1 (993 items)
- CIs: 95% percentile bootstrap over base scenes (`sceneXXXX`), 10000 resamples, seed 0. Values x100.
- Each metric follows the benchmark's public evaluation code (sources below).
- MSQA judge: MSQA GPT-score prompt (sha256 748e46cce4b8), judge openai/gpt-oss-20b at http://127.0.0.1:8011/v1, T=0, 1 concurrent request(s)
- Caption metrics: pycocoevalcap 1.2 (PTB tokenizer, Java)

## Scores

| bench | metric | value | 95% CI | units | items | scenes | note |
|---|---|---:|---|---:|---:|---:|---|
| ScanQA | **EM@1** | 27.0 | [18.8, 35.8] | 100 | 100 | 71 |  |
| ScanQA | EM-R@1 | 47.0 | [37.1, 57.3] | 100 | 100 | 71 |  |
| ScanQA | BLEU-1 | 39.6 | [32.6, 46.9] | 100 | 100 | 71 |  |
| ScanQA | BLEU-2 | 15.7 | [8.3, 22.8] | 100 | 100 | 71 |  |
| ScanQA | BLEU-3 | 7.7 | [0.0, 14.2] | 100 | 100 | 71 |  |
| ScanQA | BLEU-4 | 0.0 | [0.0, 0.0] | 100 | 100 | 71 |  |
| ScanQA | ROUGE-L | 46.0 | [38.4, 53.9] | 100 | 100 | 71 |  |
| ScanQA | METEOR | 18.4 |  | 100 | 100 | 71 | corpus METEOR (from aggregate statistics): no CI |
| ScanQA | CIDEr | 80.1 | [62.4, 98.1] | 100 | 100 | 71 | subset CIDEr: IDF from the scored items, not comparable with full-split CIDEr |
| Scan2Cap | **CIDEr@0.5** | 30.1 | [24.1, 35.1] | 100 | 100 | 100 | subset CIDEr: IDF from the scored items, not comparable with full-split CIDEr |
| Scan2Cap | BLEU-4@0.5 | 17.3 | [15.4, 19.2] | 100 | 100 | 100 |  |
| Scan2Cap | METEOR@0.5 | 26.0 |  | 100 | 100 | 100 | corpus METEOR (from aggregate statistics): no CI |
| Scan2Cap | ROUGE-L@0.5 | 46.6 | [44.9, 48.4] | 100 | 100 | 100 |  |
| SQA3D | **EM@1** | 42.0 | [33.3, 50.9] | 100 | 100 | 67 |  |
| SQA3D | EM-R@1 | 58.0 | [48.9, 67.0] | 100 | 100 | 67 |  |
| Real-3DQA | **EM** | 38.0 | [28.6, 47.1] | 100 | 100 | 67 |  |
| Real-3DQA | EM-R | 45.0 | [35.4, 54.4] | 100 | 100 | 67 |  |
| MSQA | **GPT-score** | 39.8 | [30.6, 48.9] | 100 | 100 | 67 | MSQA GPT-score prompt (sha256 748e46cce4b8), judge openai/gpt-oss-20b at http://127.0.0.1:8011/v1, T=0, 1 concurrent request(s) |
| MSQA | EM-R | 27.0 | [18.5, 36.4] | 100 | 100 | 67 |  |
| MSQA | EM | 15.0 | [7.9, 23.1] | 100 | 100 | 67 |  |
| RelSpatialQA | **acc** | 0.0 | [0.0, 0.0] | 31 groups | 93 | 31 | group accuracy: every question of the group EM-R correct |
| RelSpatialQA | EM-R | 30.1 | [19.8, 40.0] | 93 | 93 | 31 |  |
| RelSpatialQA | EM | 17.2 | [9.0, 25.6] | 93 | 93 | 31 |  |
| AbsSpatialQA | **acc** | 70.0 | [60.6, 78.9] | 100 | 100 | 71 |  |
| AbsSpatialQA | EM-R | 70.0 | [60.6, 78.9] | 100 | 100 | 71 |  |
| AbsSpatialQA | EM | 70.0 | [60.6, 78.9] | 100 | 100 | 71 |  |
| 3D-POPE | **accuracy** | 69.0 | [59.4, 78.0] | 100 | 100 | 79 |  |
| 3D-POPE | precision | 65.6 | [53.3, 77.3] | 100 | 100 | 79 |  |
| 3D-POPE | recall | 82.4 | [71.7, 92.0] | 100 | 100 | 79 |  |
| 3D-POPE | F1 | 73.0 | [62.7, 81.7] | 100 | 100 | 79 |  |
| 3D-POPE | yes-ratio | 64.0 | [54.4, 73.3] | 100 | 100 | 79 |  |
| 3D-POPE | accuracy (clean) | 73.1 | [64.0, 82.2] | 93 | 100 | 79 | without label_suspect items |
| 3D-POPE | precision (clean) | 72.4 | [61.0, 83.6] | 93 | 100 | 79 |  |
| 3D-POPE | recall (clean) | 82.4 | [71.8, 92.0] | 93 | 100 | 79 |  |
| 3D-POPE | F1 (clean) | 77.1 | [67.9, 85.2] | 93 | 100 | 79 |  |
| 3D-POPE | yes-ratio (clean) | 62.4 | [52.4, 72.2] | 93 | 100 | 79 |  |
| ScanRefer | **Acc@0.25** | 22.0 | [14.0, 30.0] | 100 | 100 | 100 |  |
| ScanRefer | Acc@0.5 | 16.0 | [9.0, 23.0] | 100 | 100 | 100 |  |
| Multi3DRefer | **F1@0.25** | 14.9 | [8.6, 22.2] | 100 | 100 | 71 |  |
| Multi3DRefer | F1@0.5 | 12.0 | [6.0, 18.9] | 100 | 100 | 71 |  |

## 3D-POPE confusion (yes = positive)

| subset | n | TP | FP | TN | FN | accuracy | precision | recall | F1 | yes-ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 100 | 42 | 22 | 27 | 9 | 69.0 | 65.6 | 82.4 | 73.0 | 64.0 |
| without label_suspect | 93 | 42 | 16 | 26 | 9 | 73.1 | 72.4 | 82.4 | 77.1 | 62.4 |
| random | 34 | 11 | 8 | 11 | 4 | 64.7 | 57.9 | 73.3 | 64.7 | 55.9 |
| popular | 33 | 14 | 5 | 9 | 5 | 69.7 | 73.7 | 73.7 | 73.7 | 57.6 |
| adversarial | 33 | 17 | 9 | 7 | 0 | 72.7 | 65.4 | 100.0 | 79.1 | 78.8 |

## Multi3DRefer by eval_type

| eval_type | n | F1@0.25 | F1@0.5 |
|---|---:|---:|---:|
| zt_w_d | 20 | 5.0 | 5.0 |
| zt_wo_d | 20 | 20.0 | 20.0 |
| st_w_d | 20 | 23.3 | 23.3 |
| st_wo_d | 20 | 10.0 | 0.0 |
| mt | 20 | 16.2 | 11.7 |

## Counts and notes

- ScanQA: n_missing_pred 0, n_empty_pred 0
- Scan2Cap: n_missing_pred 0, n_empty_pred 0, n_iou_ge_0.5 100, n_unasked_corpus_objects 0; subset: corpus objects without an item are left out
- SQA3D: n_missing_pred 0, n_empty_pred 0
- Real-3DQA: n_missing_pred 0, n_empty_pred 0
- MSQA: n_missing_pred 0, n_empty_pred 1, n_judge_unscored 0, n_judge_out_of_range 0
- RelSpatialQA: n_missing_pred 0, n_empty_pred 0, n_groups 31
- AbsSpatialQA: n_missing_pred 0, n_empty_pred 0
- 3D-POPE: n_missing_pred 0, n_empty_pred 1, n_label_suspect 7
- ScanRefer: n_missing_pred 0, n_empty_pred 1, n_out_of_range_indices 0, n_gt_object_not_found 0
- Multi3DRefer: n_missing_pred 0, n_pred_with_point_groups 99, n_out_of_range_indices 0, n_gt_object_not_found 0, n_pred_boxes_0 8, n_pred_boxes_1 82, n_pred_boxes_2 5, n_pred_boxes_3 3, n_pred_boxes_4 1, n_pred_boxes_7 1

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
