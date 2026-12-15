"""Each benchmark's own public metric, as pure functions plus scene-cluster bootstrap CIs.

- :mod:`.text`: answer normalisation and EM / EM-R / POPE / multiple-choice rules.
- :mod:`.coco`: PTB tokenizer, BLEU, ROUGE-L, METEOR and a resamplable CIDEr (pycocoevalcap 1.2).
- :mod:`.boxes`: axis-aligned box IoU, ScanRefer Acc@k, Multi3DRefer F1@k.
- :mod:`.bootstrap`: scene-cluster percentile bootstrap.
- :mod:`.benches`: one scorer per benchmark (the table of metrics and sources is in its docstring).
"""

from pcharness.eval.bench.metrics.benches import (BENCHES, REFER, BenchScore, Context, Metric, pred_answer,
                                                  pred_groups, score_bench)

__all__ = ["BENCHES", "BenchScore", "Context", "Metric", "REFER", "pred_answer", "pred_groups", "score_bench"]
