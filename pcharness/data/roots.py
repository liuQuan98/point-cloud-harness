"""Dataset roots from ``configs/data.yaml`` plus an optional local override file.

**Every adapter and loader resolves dataset paths through** :func:`roots`; nothing hard-codes a dataset mount
point. Dataset roots are read-only.

Configuration files
-------------------
- ``configs/data.yaml`` (committed) is a template: one key per dataset download, grouped in *profiles*
  (``default``: placeholder paths under ``data/``).
- ``configs/data.local.yaml`` (gitignored), or the file named by ``$PCH_DATA_LOCAL``, holds your real paths. It has
  the same layout; its profiles are merged over the template's key by key (and may add new profiles). A top-level
  ``profile: <name>`` key selects the default profile (the local file's wins over the template's).

Relative paths are resolved against the repository root; ``~`` is expanded.

Profile selection: the ``profile`` argument, else ``$PCH_DATA_PROFILE``, else the ``profile:`` key, else
``default``.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "data.yaml"
LOCAL_CONFIG = REPO_ROOT / "configs" / "data.local.yaml"
PROFILE_ENV = "PCH_DATA_PROFILE"
LOCAL_ENV = "PCH_DATA_LOCAL"
#: Reserved top-level key naming the default profile.
PROFILE_KEY = "profile"
DEFAULT_PROFILE = "default"


class DataRoots(Mapping[str, Path]):
    """Read-only mapping from root key (``s3dis``, ``scannet_scans``, ...) to an absolute ``Path``, plus the chosen
    ``profile`` and the ``config`` file it came from. Paths are not required to exist."""

    def __init__(self, profile: str, paths: dict[str, Path], config: Path) -> None:
        self.profile = profile
        self.config = config
        self._paths = dict(paths)

    def __getitem__(self, key: str) -> Path:
        try:
            return self._paths[key]
        except KeyError:
            raise KeyError(f"no dataset root {key!r} in profile {self.profile!r} of {self.config}") from None

    def __iter__(self) -> Iterator[str]:
        return iter(self._paths)

    def __len__(self) -> int:
        return len(self._paths)

    def __repr__(self) -> str:
        return f"DataRoots(profile={self.profile!r}, {len(self)} roots)"


def _load(config: Path) -> dict:
    with open(config, encoding="utf-8") as f:
        doc = yaml.safe_load(f) or {}
    if not isinstance(doc, dict):
        raise ValueError(f"{config}: expected a mapping of profiles")
    return doc


def local_config_path(config: str | os.PathLike | None = None) -> Path | None:
    """The local override file in effect: ``$PCH_DATA_LOCAL`` if set, else ``configs/data.local.yaml`` when it
    exists and ``config`` is the default template. None when there is none."""
    env = os.environ.get(LOCAL_ENV)
    if env:
        p = Path(env).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"${LOCAL_ENV} names a missing file: {p}")
        return p
    if config is None or Path(config).resolve() == DEFAULT_CONFIG.resolve():
        return LOCAL_CONFIG if LOCAL_CONFIG.is_file() else None
    return None


def merged_config(config: str | os.PathLike | None = None) -> tuple[dict, Path, Path | None]:
    """``(merged document, template path, local path or None)``: the local file's profiles merged over the
    template's, key by key."""
    cfg = Path(config) if config else DEFAULT_CONFIG
    doc = _load(cfg)
    local = local_config_path(config)
    if local is not None:
        for name, value in _load(local).items():
            if name == PROFILE_KEY:
                doc[PROFILE_KEY] = value
            elif isinstance(value, dict):
                base = doc.get(name) if isinstance(doc.get(name), dict) else {}
                doc[name] = {**base, **value}
            else:
                raise ValueError(f"{local}: profile {name!r} must be a mapping")
    return doc, cfg, local


def _profile_names(doc: dict) -> list[str]:
    return sorted(k for k, v in doc.items() if k != PROFILE_KEY and isinstance(v, dict))


def profiles(config: str | os.PathLike | None = None) -> list[str]:
    """Profile names defined in the (merged) config."""
    return _profile_names(merged_config(config)[0])


def roots(profile: str | None = None, config: str | os.PathLike | None = None) -> DataRoots:
    """Resolve dataset roots for ``profile`` (see the module docstring for the selection rule). Raises ValueError
    for an unknown profile.

    Absent roots: ``roots().get(key)`` returns ``None`` for an absent or unconfigured root (a key missing from the
    profile, or set to null in the config); there is no sentinel type. ``roots()[key]`` raises KeyError for it.
    Configured paths are returned whether or not they exist on disk."""
    doc, cfg, local = merged_config(config)
    if profile is None:
        profile = os.environ.get(PROFILE_ENV) or None
    if profile is None:
        profile = str(doc.get(PROFILE_KEY) or DEFAULT_PROFILE)
    if profile == PROFILE_KEY or not isinstance(doc.get(profile), dict):
        src = f"{cfg}" + (f" + {local}" if local else "")
        raise ValueError(f"unknown data profile {profile!r}; {src} define {_profile_names(doc)}")
    paths = {}
    for key, value in doc[profile].items():
        if value is None or str(value).strip() == "":  # unconfigured: absent from the mapping (get() -> None)
            continue
        p = Path(str(value)).expanduser()
        paths[key] = p if p.is_absolute() else REPO_ROOT / p
    return DataRoots(profile, paths, local or cfg)
