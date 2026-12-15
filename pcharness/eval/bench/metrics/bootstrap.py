"""Scene-cluster bootstrap confidence intervals.

Items of one ScanNet scene are not independent (same room, often the same objects), so the resampling unit is the
base scene ``sceneXXXX`` (rescans ``_00``/``_01`` fall in one cluster). Method: percentile 95% interval over 10,000
resamples, seed 0, drawn as ``numpy.random.default_rng(0).integers(0, n_clusters, (n_boot, n_clusters))`` over the
sorted cluster labels. A metric is either a sum of per-unit statistics reduced by an aggregator (:data:`AGG`: a
ratio, corpus BLEU-n, the POPE confusion metrics) or a callable on unit weights (corpus CIDEr, recomputed with its
IDF on every resample).
"""

from __future__ import annotations

import re
from typing import Any, Callable

import numpy as np

from pcharness.eval.bench.metrics.coco import agg_bleu

N_BOOT = 10000
SEED = 0
ALPHA = 0.05


def base_scene(scan: str) -> str:
    """Cluster label of a scan: ``sceneXXXX`` (the scan id itself if it does not look like a ScanNet scan)."""
    m = re.match(r"(scene\d{4})", scan or "")
    return m.group(1) if m else (scan or "")


def agg_ratio(S: np.ndarray) -> np.ndarray:
    """``S[..., 0]`` summed values over ``S[..., 1]`` units (a mean or an accuracy)."""
    return S[..., 0] / np.maximum(S[..., 1], 1e-12)


def _div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def pope_acc(S: np.ndarray) -> np.ndarray:
    """POPE from summed ``[TP, FP, TN, FN]``: accuracy."""
    return _div(S[..., 0] + S[..., 2], S.sum(-1))


def pope_precision(S: np.ndarray) -> np.ndarray:
    return _div(S[..., 0], S[..., 0] + S[..., 1])


def pope_recall(S: np.ndarray) -> np.ndarray:
    return _div(S[..., 0], S[..., 0] + S[..., 3])


def pope_f1(S: np.ndarray) -> np.ndarray:
    p, r = pope_precision(S), pope_recall(S)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((p + r) > 0, 2 * p * r / np.where((p + r) > 0, p + r, 1), np.nan)


def pope_yes(S: np.ndarray) -> np.ndarray:
    """Share of "yes" predictions."""
    return _div(S[..., 0] + S[..., 1], S.sum(-1))


AGG: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "ratio": agg_ratio, "pope_acc": pope_acc, "pope_precision": pope_precision, "pope_recall": pope_recall,
    "pope_f1": pope_f1, "pope_yes": pope_yes,
    **{f"bleu{n}": (lambda S, n=n: agg_bleu(S, n)) for n in (1, 2, 3, 4)}}


class Resampler:
    """Scene-cluster resampling of one set of units: ``counts[b, c]`` is how often cluster ``c`` is drawn in
    resample ``b``."""

    CHUNK = 500         # resamples per block for metrics recomputed on each resample (CIDEr)

    def __init__(self, clusters: list[str], n_boot: int = N_BOOT, seed: int = SEED) -> None:
        self.labels, self.inv = np.unique(np.asarray(clusters, dtype=object).astype(str), return_inverse=True)
        g = len(self.labels)
        self.counts = np.zeros((n_boot, g))
        if g:
            idx = np.random.default_rng(seed).integers(0, g, size=(n_boot, g))
            np.add.at(self.counts, (np.repeat(np.arange(n_boot), g), idx.ravel()), 1.0)

    def sums(self, stats: np.ndarray) -> np.ndarray:
        out = np.zeros((len(self.labels), stats.shape[1]))
        np.add.at(out, self.inv, stats)
        return out

    def boot(self, stats: Any, agg: str) -> tuple[float, np.ndarray]:
        """Point value and resampled values. ``stats``: per-unit statistics ``[n_units, d]`` reduced by
        ``AGG[agg]``, or a callable evaluated on unit weights ``counts[b, cluster of unit]``."""
        if callable(stats):
            n = len(self.inv)
            pt = float(stats(np.ones((1, n)))[0])
            parts = [stats(self.counts[b:b + self.CHUNK][:, self.inv]) for b in range(0, len(self.counts),
                                                                                        self.CHUNK)]
            return pt, np.concatenate(parts) if parts else np.zeros(0)
        f = AGG[agg]
        stats = np.asarray(stats, float).reshape(len(self.inv), -1)
        return float(f(stats.sum(0))), f(self.counts @ self.sums(stats))


def ci(boots: np.ndarray, alpha: float = ALPHA) -> list[float] | None:
    """Percentile interval of the resampled values (NaN resamples ignored); None if there are none."""
    b = np.asarray(boots, float)
    b = b[np.isfinite(b)]
    if b.size == 0:
        return None
    lo, hi = np.quantile(b, [alpha / 2, 1 - alpha / 2])
    return [float(lo), float(hi)]


__all__ = ["AGG", "ALPHA", "N_BOOT", "Resampler", "SEED", "base_scene", "ci"]
