"""``synthetic`` adapter: the fixtures through the adapter registry."""

from __future__ import annotations

import os
from typing import Any

from pcharness.data.adapters import DatasetAdapter, register_adapter
from pcharness.scene import fixtures
from pcharness.scene.loaded import LoadedScene


@register_adapter
class SyntheticAdapter(DatasetAdapter):
    """``load("boxes3", gt_dir=None)`` returns :func:`pcharness.scene.fixtures.make` (no dataset root)."""

    name = fixtures.ADAPTER
    version = fixtures.ADAPTER_VERSION
    root_key = None

    def list_scenes(self, profile: str | None = None, split: str | None = None) -> list[str]:
        """The fixture names (no dataset root, so ``profile`` is ignored). The fixtures have no splits: ``split``
        must be None (ValueError otherwise)."""
        if split is not None:
            raise ValueError(f"the synthetic fixtures have no splits, got split={split!r}")
        return sorted(fixtures.NAMES)

    def load(self, scene_id: str, *, gt_dir: str | os.PathLike | None = None, **opts: Any) -> LoadedScene:
        if opts:
            raise TypeError(f"unknown synthetic load options {sorted(opts)}")
        return fixtures.make(scene_id, gt_dir=gt_dir)
