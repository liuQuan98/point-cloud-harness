"""Shared check for the data tests: no GT is reachable from a LoadedScene."""

from __future__ import annotations

import dataclasses
import json
import re

import numpy as np

from pcharness.scene.loaded import LoadedScene

GEOMETRY_ARRAYS = {"xyz": np.float64, "rgb": np.uint8, "normals": np.float32, "intensity": np.float32,
                   "source_index": np.int64}


def assert_no_gt_reachable(s: LoadedScene) -> None:
    """Every attribute of ``s`` is a known geometry field; arrays are only the geometry arrays with their dtypes;
    ``meta`` is small JSON with no arrays; the GT sidecar is a path string to a JSON manifest, never contents."""
    names = {f.name for f in dataclasses.fields(s)}
    assert set(vars(s)) == names
    for name in names:
        v = getattr(s, name)
        if isinstance(v, np.ndarray):
            assert name in GEOMETRY_ARRAYS, name
            assert v.dtype == GEOMETRY_ARRAYS[name] and not v.flags.writeable
    public = [a for a in dir(s) if not a.startswith("_")]
    assert not [a for a in public if re.search(r"segment|instance|label|semantic|annot|bbox|box", a)]
    assert s.coord.display_subsample is None
    text = json.dumps(s.meta)  # JSON-serialisable
    assert len(text) < 1000
    assert not any(isinstance(v, (list, dict, np.ndarray)) for v in s.meta.values())
    assert isinstance(s.gt_sidecar_path, str) and s.gt_sidecar_path.endswith(".json")
