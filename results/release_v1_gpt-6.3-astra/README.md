# Results: `release_v1` predictions of GPT-6.3 Astra

The same setup and items as [results/release_v1/](../release_v1/README.md), with the model `gpt-6.3-astra` instead of
`gpt-6-astra`. The two are compared in [docs/MODEL_COMPARISON.md](../../docs/MODEL_COMPARISON.md). The files have the
same names and formats as there.

Regrade (needs ScanNet, the benchmark downloads and the `eval` extra; no model and no judge):

```bash
python -m pcharness.eval.bench.loaders --write-gt outputs/gt
python -m pcharness.eval.bench.grade --gt outputs/gt --preds results/release_v1_gpt-6.3-astra/preds --subset release_v1 \
  --judge-scores results/release_v1_gpt-6.3-astra/judge_scores.json --out outputs/regrade_gpt-6.3-astra
```
