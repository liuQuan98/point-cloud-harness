"""Recompute Mask3D's S3DIS colour normalisation (``Area_k_color_mean_std.yaml``) from the S3DIS colours.

Mask3D's ``datasets/preprocessing/s3dis_preprocessing.py`` stores, per room, ``mean(c/255)`` and ``mean((c/255)^2)``
per channel over every raw point, then for area ``k`` averages those per-room values over the rooms of the *other*
five areas: ``mean = avg(room means)``, ``std = sqrt(avg(room second moments) - mean^2)``. The checkpoint trained
with area ``k`` held out normalises colours with these numbers. The preprocessed yaml files are not shipped with the
checkpoints, so this script rebuilds them from the same raw colours (Pointcept ``color.npy``, one row per raw point)
and prints the constants that ``pcharness/segment/mask3d_worker.py`` hard-codes.

Reads colours only (no labels). Runs in the ``pcharness`` env: ``python envs/mask3d/s3dis_color_stats.py``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pcharness.data import roots  # noqa: E402


def main() -> None:
    root = roots("server")["s3dis"]
    per_area: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for area in [f"Area_{k}" for k in range(1, 7)]:
        rooms = sorted(p.parent for p in (root / area).glob("*/color.npy"))
        for room in rooms:
            c = np.load(room / "color.npy", allow_pickle=False).astype(np.float64) / 255.0
            per_area.setdefault(area, []).append((c.mean(0), (c ** 2).mean(0)))
    out = {}
    for k in range(1, 7):
        others = [m for a, v in per_area.items() if a != f"Area_{k}" for m in v]
        mean = np.mean([m for m, _ in others], axis=0)
        std = np.sqrt(np.mean([s for _, s in others], axis=0) - mean ** 2)
        out[f"Area_{k}"] = {"mean": [float(x) for x in mean], "std": [float(x) for x in std],
                            "n_rooms": len(others)}
    out["rooms_per_area"] = {a: len(v) for a, v in sorted(per_area.items())}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
