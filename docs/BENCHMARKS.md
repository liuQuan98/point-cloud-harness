# Benchmarks: protocol, task text, metrics

The evaluator (`pcharness/eval/bench/`) turns items of ten ScanNet benchmarks into harness tasks, runs the agent on
them, and grades the predictions with each benchmark's public metric. Downloads and folder layout:
[DATA.md](DATA.md). Commands: [README, "Benchmarking"](../README.md#benchmarking).

## Benchmarks and splits

| benchmark | items read | task type | item id |
|---|---|---|---|
| ScanQA | validation set, `ScanQA_v1.0_val.json` (4675) | open question | `question_id` |
| Scan2Cap | ScanRefer val objects matched to Mask3D proposals, `scan2cap_mask3d_val.json` | caption of a given object | `<scan>\|<object id>` |
| SQA3D | test set, balanced (3519) | situated question | `question_id` |
| Real-3DQA | debiased test set, `debiased_test.jsonl` | situated question | `question_id` |
| MSQA | test set, pure-text release (826) | situated question | `msqa_<index>` |
| RelSpatialQA | `Rel_SpatialQA.json`, with the [fix](#shipped-fixes) | open question, scored in groups | `question_id` |
| AbsSpatialQA | `Abs_SpatialQA.json` | multiple choice (4 coordinates) | `question_id` |
| 3D-POPE | ScanNet200, template 1: random, popular, adversarial | yes / no | the release's `id` |
| ScanRefer | `ScanRefer_filtered_val.json` | ground one object | `<scan>\|<object id>\|<ann id>` |
| Multi3DRefer | `multi3drefer_val.json` | ground zero, one or several objects | `<scan>\|<ann id>` |

`python -m pcharness.eval.bench.loaders --write-gt OUT` writes one ground-truth row per item to `OUT/<bench>.jsonl`
(the question, the reference answers and what the metric needs). Only the evaluator reads these rows.

## Episode protocol

Every item becomes one agent episode under the same rules:

- **Scene:** the item's ScanNet scan, all mesh vertices, axis-aligned, no voxelisation. The agent sees it under a
  neutral id (`scannet_neutral:scene-<10 hex>`), never the scan name. Task ids are hashes too.
- **What the agent gets:** the system prompt, the task text (below), a first image (a four-view overview with the
  walls nearest each camera cut away), and for some benchmarks one extra input: the observer pose (situated
  questions, through `view.ego`) or the object to describe (Scan2Cap, outlined in cyan in the views). Nothing else:
  a payload check refuses any task whose text contains a scan name, an item id, a benchmark name or a reference
  answer.
- **Tools:** track T1 with edits off. Mask3D candidates are a separate condition (`--proposal-mask3d off|masks|labels`);
  with `labels` the candidates carry Mask3D's predicted class names. The masks are computed by the harness from the
  scene's points ([MASK3D.md](../pcharness/segment/MASK3D.md)).
- **Budget:** `--max-requests` (at most 10) model requests per item, shown to the model in every observation; up to
  4 actions per request (`--max-batch`). Images are not capped by default.
- **Answer:** the text of `answer.final` for question and caption tasks; for ScanRefer and Multi3DRefer the points
  of the handles grounded with role `target`. A run that ends without an answer counts as an empty answer.
- **Ground truth never reaches the agent.** It is not in the task, the prompt, the run directory or the events; the
  GUI's "Show ground truth" view reads it in a separate evaluator process for display only.

Experiment settings (track, Mask3D condition, batch size, first view, request caps) are locked when an experiment
starts, so a resumed run cannot mix settings. `experiment.json` records them; each run's `run.json` records its own
configuration and the model.

## Task text

Each item is filled into one of six fixed templates. The question, situation or description is inserted verbatim.

**Open question** (ScanQA, RelSpatialQA). Situated questions (SQA3D, MSQA, Real-3DQA) use the same text with a
`Situation: {situation}` line and the line "The observer's pose (position and facing direction) is available through
view.ego." before the question.

```text
Answer the question about the scene.
Use a short noun phrase or spatial phrase, usually 1–5 words.
Use an Arabic numeral for a count.
Do not repeat the question.
Provide your single best answer, without alternatives or explanation.
Do not replace object names with view IDs or object IDs.

Question: {question}
Answer:
```

**Yes / no** (3D-POPE):

```text
Determine whether the object category asked about is present
in the scanned scene represented by the point cloud.
Do not infer presence merely because an object would normally
occur in this type of room.
Return exactly one word: Yes or No.

Question: {question}
Answer:
```

**Multiple choice** (AbsSpatialQA; the four coordinate options are part of the question):

```text
Coordinates are in metres in the scene frame (world): z points up; x and y are horizontal.
Question: {question}
Answer with exactly one letter: A, B, C or D.
```

**Caption** (Scan2Cap), preceded by five example descriptions of other objects from ScanRefer's *training* set
(other scenes), shown for the expected style only:

```text
Describe the given object (outlined in cyan in the views) in one sentence, as in a dense-captioning dataset: its appearance and its position relative to nearby objects.
Answer:
```

**Grounding** (ScanRefer, Multi3DRefer):

```text
Find every object that the description refers to: it may be zero, one or several objects.
Ground every point of the described object (all of them if several) in answer.final with role "target"; ground nothing if no object matches.
Give a short answer text (e.g. the object's name); only the grounding is scored.

Description: {question}
Answer:
```

## Metrics and their sources

Each metric follows the benchmark's public evaluation code. Free-form answers are compared after the answer
normalisation used by SQA3D and LEO.

| benchmark | metrics (primary first) | reference implementation |
|---|---|---|
| ScanQA | EM@1, EM-R@1, BLEU-1..4, ROUGE-L, METEOR, CIDEr | ScanQA `scripts/score.py` ([ATR-DBI/ScanQA](https://github.com/ATR-DBI/ScanQA)); EM-R (refined EM) as defined by LEO |
| Scan2Cap | CIDEr@0.5, BLEU-4@0.5, METEOR@0.5, ROUGE-L@0.5 | Chat-Scene `utils/eval.py` `calc_scan2cap_score` ([ZzZZCHS/Chat-Scene](https://github.com/ZzZZCHS/Chat-Scene)) |
| SQA3D | EM@1, EM-R@1 | SQA3D `LLM/eval_sqa3d_llm.py` ([SilongYong/SQA3D](https://github.com/SilongYong/SQA3D)); EM-R of LEO `evaluator/sqa3d_eval.py` ([embodied-generalist](https://github.com/embodied-generalist/embodied-generalist)) |
| Real-3DQA | EM, EM-R | Real-3DQA `evaluate_debiased_exact_match.py` ([xianzhengma/Real-3DQA](https://github.com/xianzhengma/Real-3DQA)) |
| MSQA | GPT-score, EM-R, EM | MSQA `evaluator/evaluate_msqa.py`, `evaluator/utils.py` ([MSR3D/MSR3D](https://github.com/MSR3D/MSR3D)); judge prompt: [arXiv 2409.02389](https://arxiv.org/abs/2409.02389), Appendix B.1.1 |
| RelSpatialQA | group accuracy, EM-R, EM | ScanReQA `evaluate/em_acc_recall.py` ([EmbodiedCity/ScanReQA.code](https://github.com/EmbodiedCity/ScanReQA.code)) |
| AbsSpatialQA | accuracy, EM-R, EM | same as RelSpatialQA |
| 3D-POPE | accuracy, precision, recall, F1, yes-ratio | POPE `evaluate.py` ([RUCAIBox/POPE](https://github.com/RUCAIBox/POPE)), as used by 3D-POPE ([sled-group/3D-GRAND](https://github.com/sled-group/3D-GRAND)) |
| ScanRefer | Acc@0.25, Acc@0.5 | ScanRefer `lib/eval_helper.py` ([daveredrum/ScanRefer](https://github.com/daveredrum/ScanRefer)) |
| Multi3DRefer | F1@0.25, F1@0.5, also per evaluation type | Multi3DRefer `m3drefclip/evaluation/multi3drefer_evaluator.py` ([3dlg-hcvc/multi3drefer](https://github.com/3dlg-hcvc/multi3drefer)) |

Details that matter when comparing numbers:

- **Caption metrics** (BLEU, METEOR, ROUGE-L, CIDEr) use `pycocoevalcap` 1.2 with its PTB tokenizer (Java).
  **CIDEr on a subset** takes its IDF weights from the scored items only, so it is not comparable with full-split
  CIDEr. METEOR is a corpus value and has no interval.
- **Scan2Cap** follows the Mask3D-proposal protocol: a caption counts only when the item's proposal overlaps the
  object's box with IoU >= 0.5 (otherwise it is scored as an empty caption). On a subset, corpus objects without an
  item are left out.
- **RelSpatialQA group accuracy** is the share of question groups whose every question is EM-R correct. ScanReQA's
  `recall` needs ScanQA predictions for the source questions and is not reported.
- **3D-POPE** counts "yes" as positive. It is reported on all items, without the `label_suspect` items, and per
  sampling type (random / popular / adversarial).
- **Grounding boxes.** A ground-truth box is the axis-aligned box of the object's `vh_clean_2` vertices after
  `axisAlignment` (as in ScanRefer and Multi3DRefer). A predicted box is the axis-aligned box of the predicted
  points: for ScanRefer one box over all target points; for Multi3DRefer one box per grounded object (each target
  handle), matched to the ground truth with Hungarian matching on IoU as in the Multi3DRefer evaluator.
- **Confidence intervals:** 95% percentile bootstrap, resampling base scenes (`sceneXXXX`, rescans together), 10,000
  resamples, seed 0. Items of one room are not independent, so scenes are the resampling unit.

## MSQA judge

MSQA scores open answers with an LLM judge: the prompt of the MSQA paper (Appendix B.1.1) as the system message, one
user message with the question (situation and question), the answer and the first reference answer, and the first
integer of the reply as the score s (1-5). GPT-score is the mean of (s - 1) / 4, shown x100.

The judge is your choice of model on any OpenAI-compatible endpoint. The default is a local server:

```bash
vllm serve openai/gpt-oss-20b --port 8011                 # in a separate environment with vLLM
python -m pcharness.eval.bench.grade --gt outputs/gt --preds outputs/eval/bench/<exp>/preds --subset release_v1 \
    --out outputs/grade/<exp> --judge-base-url http://127.0.0.1:8011/v1 --judge-model openai/gpt-oss-20b
```

- For reproducible scores the judge runs at temperature 0 with one request at a time (`--judge-workers 1`, the
  default): with batched requests a local server's numerics change between runs.
- A reply without an integer is retried once, then counted as score 1 and reported.
- Scores are cached in `<out>/judge_cache.jsonl`, so a re-grade only sends new or changed items;
  `--judge-scores FILE` reuses a `judge_scores.json` without judging.
- Endpoints other than localhost need `--judge-allow-remote`; `--judge-max-calls` caps the requests; a key, if
  needed, is read from the variable named by `--judge-key-env`.
- Without a judge, MSQA's GPT-score is reported as pending; its EM metrics are still computed.

## Shipped fixes

Two corrections ship in `pcharness/eval/bench/fixes/` and are applied when the files are read. The downloaded files
are never modified.

- **RelSpatialQA template fix** (`relspatialqa_fix.json`). `Rel_SpatialQA.json` contains 11 items whose question or
  answer repeats the object phrase (a template appended the object to a reversed relation that already ended with
  it), and one group of 2 items that is not a spatial relation. The 11 are corrected and the 2 dropped. Before
  anything is applied, the upstream file's sha256 and every listed item's original question and answers are checked.
- **3D-POPE label check** (`pope_label_suspect.json`). A 3D-POPE "no" item asks about a ScanNet200 category its
  generator considered absent from the scan, but some of those categories are annotated in the scan's own ScanNet
  aggregation file. An item is `label_suspect` when its label is "no", its question `Are there any <X> in the room?`
  names a ScanNet200 category exactly (or its plural), and some object of the scan's `<scan>.aggregation.json`
  carries exactly that label. Near-synonyms are not flagged. The official labels are kept; the flag lets 3D-POPE be
  reported on all items and on the items without it. `pcharness.eval.bench.fixes.pope_suspects` recomputes the list
  from your own ScanNet copy.

## Subsets

- `--subset release_v1`: the 993 items of the published results ([RESULTS.md](RESULTS.md)), about 100 per
  benchmark, spread over scenes: RelSpatialQA in whole groups (93 items, 31 groups), 3D-POPE balanced over its three
  sampling types, Scan2Cap only items whose proposal has IoU >= 0.5. The id list is
  `pcharness/eval/bench/subsets/release_v1.json`.
- `--sample N --seed S`: N items per benchmark, drawn round-robin over scenes (every scene is used before any scene
  gets a second item), stratified by sampling type (3D-POPE) and evaluation type (Multi3DRefer), whole RelSpatialQA
  groups. The ScanRefer and Multi3DRefer lists of `release_v1` are exactly `--sample 100 --seed 0`.
- `--ids-file F`: any JSONL list of `{"bench", "id"}` rows, for example `samples/items.jsonl` (the six shipped
  sample episodes).

Grade the same selection you ran: `grade --subset release_v1`, `--subset predicted` (every item with a prediction),
or a subset JSON file. Selected items without a prediction stop the grade unless `--allow-missing`.

## Predictions and outputs

The runner writes `outputs/eval/bench/<exp>/`: `experiment.json` (locked settings, call totals), `tasks.jsonl`,
`results.jsonl` (one row per attempt), one run directory per item (`<bench>/<id>/`, replayable with `pch replay` and
`pch gui --replay`) and the predictions `preds/<bench>.jsonl`: `{"id", "answer"}`, or for ScanRefer and Multi3DRefer
`{"id", "point_indices", "point_groups"}` (point ids into the scan's vertices: the union of the targets, and one list
per grounded object). The grader writes `scores.json` and `report.md`.

Calls: the dry run prints the worst-case call count per benchmark, and a live run needs `--confirm-calls N` (a hard
cap; the batch stops cleanly and can be resumed once it is reached). Transient API failures (rate limits, outages)
are waited out and retried in place by default; `--no-patient` switches to three bounded attempts.
