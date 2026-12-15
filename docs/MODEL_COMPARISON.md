# GPT-6.3 Astra and GPT-6 Astra in the harness

Both models ran the same harness on the same items. **In this harness, at medium reasoning effort, GPT-6.3 Astra
scores lower than GPT-6 Astra.** The drop is largest when the model has to point at an object (ScanRefer,
Multi3DRefer). Captioning (Scan2Cap) is the only task where it scores higher.

This compares two models *inside a harness whose prompt and protocol were developed with GPT-6 Astra*. It does not
show that GPT-6.3 Astra understands 3D scenes less well in general; see [What this does not show](#what-this-does-not-show).

## Setup

- **Items:** the `release_v1` subset, 993 items (about 100 per benchmark), the same as in [RESULTS.md](RESULTS.md).
- **Identical for both models:** the system prompt, the tools, the Mask3D candidates with their predicted class names,
  at most 10 model requests per item and up to 4 actions per request.
- **Reasoning effort:** medium for every request of both runs. Other levels were not tested.
- **Runs:** one run per model (GPT-6 Astra in November 2026, GPT-6.3 Astra in December 2026).
- **Scoring:** each benchmark's standard metric ([BENCHMARKS.md](BENCHMARKS.md#metrics-and-their-sources)), values x100.
- **Differences:** GPT-6.3 minus GPT-6 on the same items, with a 95% interval from 10,000 scene resamples (seed 0)
  that are the same for both models. **Bold** means the interval excludes 0. No correction is made for the number
  of metrics. Differences are taken before rounding.

## Scores

Main metric of each benchmark:

| benchmark | metric | GPT-6 Astra | GPT-6.3 Astra | difference [95% CI] |
|---|---|---:|---:|---|
| ScanQA | EM@1 | 29.0 | 27.0 | −2.0 [−8.3, +4.0] |
| Scan2Cap | CIDEr@0.5 | 24.8 | 30.1 | +5.3 [−0.1, +10.3] |
| SQA3D | EM@1 | 51.0 | 42.0 | −9.0 [−18.7, +1.0] |
| Real-3DQA | EM | 38.0 | 38.0 | 0.0 [−10.5, +10.3] |
| MSQA | GPT-score | 55.2 | 39.8 | **−15.5 [−25.8, −5.7]** |
| RelSpatialQA | group accuracy | 3.2 | 0.0 | −3.2 [−9.7, 0.0] |
| AbsSpatialQA | accuracy | 89.0 | 70.0 | **−19.0 [−29.4, −8.8]** |
| 3D-POPE | accuracy | 72.0 | 69.0 | −3.0 [−11.8, +6.2] |
| ScanRefer | Acc@0.25 | 54.0 | 22.0 | **−32.0 [−43.0, −22.0]** |
| Multi3DRefer | F1@0.25 | 55.2 | 14.9 | **−40.3 [−50.5, −29.9]** |

Other metrics:

| benchmark | metric | GPT-6 Astra | GPT-6.3 Astra | difference [95% CI] |
|---|---|---:|---:|---|
| ScanQA | EM-R@1 | 47.0 | 47.0 | 0.0 [−8.3, +8.2] |
| ScanQA | CIDEr | 87.1 | 80.1 | −7.1 [−24.5, +7.6] |
| Scan2Cap | BLEU-4@0.5 | 14.8 | 17.3 | **+2.4 [+0.6, +4.2]** |
| SQA3D | EM-R@1 | 67.0 | 58.0 | −9.0 [−18.6, 0.0] |
| Real-3DQA | EM-R | 58.0 | 45.0 | **−13.0 [−25.0, −1.0]** |
| RelSpatialQA | EM-R | 39.8 | 30.1 | −9.7 [−20.9, +1.2] |
| RelSpatialQA | EM | 26.9 | 17.2 | **−9.7 [−18.2, −1.9]** |
| 3D-POPE | accuracy, without `label_suspect` | 76.3 | 73.1 | −3.2 [−12.5, +6.7] |
| 3D-POPE | recall | 94.1 | 82.4 | −11.8 [−23.2, 0.0] |
| 3D-POPE | yes-ratio | 73.0 | 64.0 | −9.0 [−17.6, 0.0] |
| ScanRefer | Acc@0.5 | 35.0 | 16.0 | **−19.0 [−29.0, −9.0]** |
| Multi3DRefer | F1@0.5 | 43.2 | 12.0 | **−31.2 [−40.9, −21.8]** |

- **Clearly lower:** AbsSpatialQA, MSQA, ScanRefer and Multi3DRefer, and RelSpatialQA's exact match. On Real-3DQA the
  strict exact match is equal, but the more lenient EM-R drops by 13 points.
- **Clearly higher:** only Scan2Cap's BLEU-4.
- **Not settled by 100 items:** ScanQA, SQA3D, 3D-POPE and RelSpatialQA's group accuracy; their intervals include 0.
- The MSQA judge is a local model. Judging the GPT-6 answers a second time changed 6 of 100 scores and the total by
  0.3 points, far less than the difference between the models.

## What the run logs show

| on the 993 items | GPT-6 Astra | GPT-6.3 Astra |
|---|---:|---:|
| ScanRefer items that used Mask3D candidates | 94 of 100 | 26 of 100 |
| Multi3DRefer items that used Mask3D candidates | 88 of 100 | 22 of 100 |
| question-answering items that used them | 145 of 693 | 129 of 693 |
| items with at least one rejected reply or action | 84 | 539 |
| final answer sent together with other actions | 31 times | 365 times |
| items without an answer | 1 | 3 |

**GPT-6.3 Astra seldom picks the Mask3D candidates when grounding.** The model chooses where its candidate objects come
from. On the two grounding benchmarks GPT-6 Astra asked for Mask3D in 192 of 220 proposals. GPT-6.3 Astra did so in 51
of 310 and mostly used the geometric segmenters, which know nothing about object classes. This goes together with
the large grounding drop, though the logs alone do not prove it is the whole cause.

**It follows the reply protocol less strictly.** The harness requires the final answer to be sent alone. When it comes
with other actions, the harness runs those, rejects the answer and asks again, which costs a request.

**The rejected answers do not explain the lower question-answering scores.** Over the five benchmarks scored by exact
match (ScanQA, SQA3D, Real-3DQA, RelSpatialQA, AbsSpatialQA), on items without such an early answer, GPT-6 Astra gets
61.6% right (476 items) and GPT-6.3 Astra 51.6% (304 items).

## Cost

| on the 993 items | GPT-6 Astra | GPT-6.3 Astra |
|---|---:|---:|
| model requests | 4,132 | 4,625 |
| requests per item | 4.2 | 4.7 |
| requests per ScanRefer / Multi3DRefer item | 5.7 / 5.8 | 7.4 / 7.7 |
| prompt tokens | 36.4M | 43.6M |
| completion tokens (of which reasoning) | 0.42M (0.12M) | 1.20M (0.72M) |
| reasoning tokens per request, median | 14 | 75 |
| cost at list price | about $385 | about $397 |

Costs are estimates from the token counts at OpenAI's list prices of December 2026 per million input / output tokens:
$10 / $50 for GPT-6 Astra and $8 / $40 for GPT-6.3 Astra. The lower price is offset by more requests and longer replies.

## What this does not show

- **Whether the model or the fit to the harness is the cause.** The prompt and protocol were developed with GPT-6
  Astra. Running both models on plain images without the tools would separate the two; that has not been done for
  GPT-6.3 Astra.
- **How GPT-6.3 Astra does at higher reasoning effort,** or with a prompt adapted to it.
- **Run-to-run variation.** Each model ran once; the intervals cover the choice of scenes, not repeated runs.

## Files

Predictions, judge scores and the full report: GPT-6.3 Astra in
[results/release_v1_gpt-6.3-astra/](../results/release_v1_gpt-6.3-astra/README.md), GPT-6 Astra in
[results/release_v1/](../results/release_v1/README.md). Grading either folder gives that model's scores above.
