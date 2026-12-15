"""3D grounding metrics on axis-aligned boxes: ScanRefer Acc@k and Multi3DRefer F1@k.

Sources (public):

- **GT box.** ScanRefer (github.com/daveredrum/ScanRefer, ``data/scannet/load_scannet_data.py`` ``export``) and
  Multi3DRefer (github.com/3dlg-hcvc/multi3drefer, ``dataset/scannetv2/preprocess_all_data.py`` ``get_aabbs``) both
  use the axis-aligned box (min/max) of the object's ``vh_clean_2`` vertices after the scan's ``axisAlignment``;
  the object is the aggregation ``objectId`` whose segments cover those vertices.
- **IoU.** Multi3DRefer ``m3drefclip/util/utils.py`` ``get_batch_aabb_pair_ious``:
  ``inter / (vol1 + vol2 - inter + eps)`` with ``eps`` = float32 machine epsilon; ScanRefer's ``box3d_iou`` on
  axis-aligned corners is the same ratio without ``eps`` (the difference is below 1e-6 for real objects).
- **ScanRefer Acc@k** (``lib/eval_helper.py``): the share of descriptions whose predicted box has IoU >= k with the
  GT box, k = 0.25, 0.5.
- **Multi3DRefer F1@k** (``m3drefclip/evaluation/multi3drefer_evaluator.py``): per description, a square IoU matrix
  (side = max(#pred, #gt), zero padded), Hungarian matching that maximises IoU (``linear_sum_assignment`` on
  ``-IoU``), true positives = matched pairs among the predicted boxes with IoU >= k, ``F1 = 2 TP / (#pred + #gt)``;
  a description with no target scores 1 if nothing is predicted, else 0. The benchmark value is the mean F1 over
  descriptions (overall and per ``eval_type``).

A point-set answer becomes boxes here: one box per predicted object = the AABB of that object's predicted points
(the harness's grounding handles); a ScanRefer answer is one box = the AABB of all predicted points.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

EPS32 = float(np.finfo(np.float32).eps)
THRESHOLDS = (0.25, 0.5)


def aabb(points: np.ndarray) -> np.ndarray | None:
    """``[[xmin, ymin, zmin], [xmax, ymax, zmax]]`` of ``points`` (N x 3), or None when empty."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return None
    return np.stack([pts.min(0), pts.max(0)])


def aabb_iou(a: np.ndarray | None, b: np.ndarray | None, *, float32: bool = True) -> float:
    """IoU of two min/max boxes (0 if either is None).

    ``float32=True`` (Multi3DRefer): float32 boxes and arithmetic in the reference's operation order, with ``eps`` in
    the denominator, so threshold ties (an IoU of exactly 0.5) resolve as in the reference. ``float32=False``
    (ScanRefer ``box3d_iou``): float64, no ``eps``."""
    if a is None or b is None:
        return 0.0
    dt = np.float32 if float32 else np.float64
    a, b = np.asarray(a, dt), np.asarray(b, dt)
    zero = dt(0)
    lo, hi = np.maximum(a[0], b[0]), np.minimum(a[1], b[1])
    inter = np.maximum(hi[0] - lo[0], zero) * np.maximum(hi[1] - lo[1], zero) * np.maximum(hi[2] - lo[2], zero)
    va = (a[1, 0] - a[0, 0]) * (a[1, 1] - a[0, 1]) * (a[1, 2] - a[0, 2])
    vb = (b[1, 0] - b[0, 0]) * (b[1, 1] - b[0, 1]) * (b[1, 2] - b[0, 2])
    if float32:
        return float(inter / (va + vb - inter + np.float32(EPS32)))
    union = va + vb - inter
    return float(inter / union) if union > 0 else 0.0


def acc_at(iou: float, thresholds: Sequence[float] = THRESHOLDS) -> list[int]:
    """ScanRefer per-description hits: ``[iou >= k for k in thresholds]``."""
    return [int(iou >= k) for k in thresholds]


def f1_at(pred_boxes: Sequence[np.ndarray], gt_boxes: Sequence[np.ndarray],
          thresholds: Sequence[float] = THRESHOLDS) -> list[float]:
    """Multi3DRefer per-description F1 at each threshold (see the module docstring)."""
    from scipy.optimize import linear_sum_assignment

    n_p, n_g = len(pred_boxes), len(gt_boxes)
    if n_g == 0:
        return [1.0 if n_p == 0 else 0.0 for _ in thresholds]
    side = max(n_p, n_g)
    m = np.zeros((side, side), dtype=np.float32)
    for i, p in enumerate(pred_boxes):
        for j, g in enumerate(gt_boxes):
            m[i, j] = aabb_iou(g, p)          # the reference passes (gt, pred)
    rows, cols = linear_sum_assignment(m * -1)
    out = []
    for k in thresholds:
        tp = sum(1 for i in range(n_p) if m[rows[i], cols[i]] >= k)
        out.append(2 * tp / (n_p + n_g))
    return out


def object_box(xyz: np.ndarray, instance: np.ndarray, object_id: int) -> np.ndarray | None:
    """GT box of one object: AABB of the points whose instance id is ``object_id``."""
    return aabb(np.asarray(xyz)[np.asarray(instance) == int(object_id)])


def points_box(xyz: np.ndarray, indices: Sequence[int]) -> tuple[np.ndarray | None, int]:
    """AABB of the predicted points ``xyz[indices]`` and the number of out-of-range indices dropped."""
    idx = np.asarray(list(indices), dtype=np.int64)
    ok = (idx >= 0) & (idx < len(xyz))
    return aabb(np.asarray(xyz)[idx[ok]]), int((~ok).sum())


__all__ = ["EPS32", "THRESHOLDS", "aabb", "aabb_iou", "acc_at", "f1_at", "object_box", "points_box"]
