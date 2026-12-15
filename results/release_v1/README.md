# Results: `release_v1` predictions

The agent's predictions behind the [README results](../../README.md#results) and
[docs/RESULTS.md](../../docs/RESULTS.md): model `gpt-6-astra`, track T1 with Mask3D candidates and their class names,
at most 10 model requests per item, on the `release_v1` subset (993 items, about 100 per benchmark). The same items with
GPT-6.3 Astra: [results/release_v1_gpt-6.3-astra/](../release_v1_gpt-6.3-astra/README.md).

| file | content |
|---|---|
| `preds/<bench>.jsonl` | one row per item, keyed by the benchmark's original item id: `{"id", "answer"}`; for ScanRefer and Multi3DRefer `{"id", "point_indices", "point_groups"}`, vertex indices into the ScanNet `_vh_clean_2.ply` of the scan (no scan data) |
| `judge_scores.json` | the MSQA GPT-score judge's score per item (judge `openai/gpt-oss-20b`, local, temperature 0, MSQA's prompt) |
| `scores.json`, `report.md` | the grader's output for these predictions |

## Regrade

Needs ScanNet and the benchmark downloads ([docs/DATA.md](../../docs/DATA.md)) and the `eval` extra
([docs/INSTALL.md](../../docs/INSTALL.md)); no model and no judge, since the judge scores are reused:

```bash
python -m pcharness.eval.bench.loaders --write-gt outputs/gt
python -m pcharness.eval.bench.grade --gt outputs/gt --preds results/release_v1/preds --subset release_v1 \
  --judge-scores results/release_v1/judge_scores.json --out outputs/regrade
```

`outputs/regrade/scores.json` then matches `scores.json` here. To judge MSQA yourself instead, leave out
`--judge-scores` and pass a judge endpoint ([docs/BENCHMARKS.md](../../docs/BENCHMARKS.md)).
