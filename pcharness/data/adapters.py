"""Dataset adapter base class and registry. New datasets plug in here.

An adapter converts one dataset scene into a :class:`~pcharness.scene.LoadedScene` in the ``world``
frame (metres, right-handed, +Z up), records ``source_to_world`` in its ``CoordinateContract``, keeps
``source_index`` (canonical ID -> source row) and writes GT *paths* (never GT arrays) into a sidecar manifest via
:func:`write_sidecar_manifest`. Adapters resolve dataset paths only through :func:`pcharness.data.roots`.

Writing an adapter::

    @register_adapter
    class MyAdapter(DatasetAdapter):
        name = "mydata"; version = "1"; root_key = "mydata"
        def load(self, scene_id, **opts) -> LoadedScene: ...
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from pcharness.data.roots import REPO_ROOT, roots
from pcharness.scene.loaded import LoadedScene

DEFAULT_SIDECAR_DIR = REPO_ROOT / "outputs" / "sidecars"
_REGISTRY: dict[str, type["DatasetAdapter"]] = {}


class DatasetAdapter(ABC):
    """Base class. Subclasses set ``name`` (registry key, also the ``LoadedScene.adapter`` value), ``version``
    (bump when output changes) and ``root_key`` (key in ``configs/data.yaml``, or None for no dataset files)."""

    name: ClassVar[str]
    version: ClassVar[str]
    root_key: ClassVar[str | None] = None

    def root(self, profile: str | None = None) -> Path:
        """This adapter's dataset root for ``profile`` (see :func:`pcharness.data.roots`)."""
        if self.root_key is None:
            raise ValueError(f"adapter {self.name!r} has no dataset root")
        return roots(profile)[self.root_key]

    @abstractmethod
    def load(self, scene_id: str, **opts: Any) -> LoadedScene:
        """Load ``scene_id`` (dataset-specific form) as a LoadedScene. Must be deterministic for fixed options."""

    def list_scenes(self, profile: str | None = None, split: str | None = None) -> list[str]:
        """Scene IDs available under the root for data ``profile`` (sorted), optionally restricted to the
        dataset's own ``split`` (adapter-specific values; ValueError for an unknown one). The base raises
        NotImplementedError; every shipped adapter implements it."""
        raise NotImplementedError(f"adapter {getattr(self, 'name', type(self).__name__)!r} does not list scenes")


def atomic_save_npy(path: str | os.PathLike, array: np.ndarray) -> Path:
    """Save ``array`` as ``.npy`` at ``path`` atomically: a temporary file in the same directory, then
    ``os.replace``. Creates the parent directory; no pickles. Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            np.save(f, np.asarray(array), allow_pickle=False)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise
    return path


def register_adapter(cls: type[DatasetAdapter]) -> type[DatasetAdapter]:
    """Class decorator: register ``cls`` under ``cls.name``. Re-registering the same name with another class
    raises ValueError."""
    if not getattr(cls, "name", None) or not getattr(cls, "version", None):
        raise ValueError("adapter classes need non-empty 'name' and 'version'")
    prev = _REGISTRY.get(cls.name)
    if prev is not None and prev is not cls and prev.__qualname__ != cls.__qualname__:
        raise ValueError(f"adapter {cls.name!r} already registered by {prev.__qualname__}")
    _REGISTRY[cls.name] = cls
    return cls


def get_adapter(name: str) -> DatasetAdapter:
    """A fresh instance of the adapter registered as ``name``. KeyError if unknown."""
    try:
        return _REGISTRY[name]()
    except KeyError:
        raise KeyError(f"unknown adapter {name!r}; registered: {sorted(_REGISTRY)}") from None


def list_adapters() -> list[str]:
    """Registered adapter names (sorted)."""
    return sorted(_REGISTRY)


def load_scene(adapter: str, scene_id: str, **opts: Any) -> LoadedScene:
    """Load ``scene_id`` with the adapter registered as ``adapter`` (e.g. ``load_scene("s3dis",
    "Area_5/office_19", voxel_m=0.02)``, ``load_scene("synthetic", "boxes3")``)."""
    return get_adapter(adapter).load(scene_id, **opts)


def sidecar_path(adapter: str, scene_id: str, sidecar_dir: str | os.PathLike | None = None, tag: str = "") -> Path:
    """``<sidecar_dir or outputs/sidecars>/<adapter>/<scene_id with '/' -> '__'><tag>.json``."""
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", scene_id.replace("/", "__") + tag)
    out_dir = Path(sidecar_dir) if sidecar_dir is not None else DEFAULT_SIDECAR_DIR
    return out_dir / adapter / f"{safe}.json"


def write_sidecar_manifest(adapter: str, scene_id: str, manifest: dict[str, Any],
                           sidecar_dir: str | os.PathLike | None = None, tag: str = "") -> Path:
    """Write the GT sidecar manifest JSON for ``scene_id`` atomically to :func:`sidecar_path` and return the path.

    The manifest holds GT *file paths* and mapping info only; adapters never open GT files. Only ``pcharness.eval``
    opens the manifest. Skips the write when an identical file exists.
    """
    path = sidecar_path(adapter, scene_id, sidecar_dir, tag)
    text = json.dumps(manifest, indent=1, sort_keys=True) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path
