"""Playback support for recorded runs and the shipped samples (``samples/<name>/``): the dataset scene a run needs,
and a sample's reference answer.

A recorded run names its scene in ``run.json`` (``scene.scene_id``, ``scene.initial_transform``) and carries no
scene data. Runs on ScanNet (adapters ``scannet`` and ``scannet_neutral``) need the user's own ScanNet v2 copy:
:func:`scene_problem` says, without loading anything, whether that scan is present under the configured
``scannet_scans`` root, and names the scan and the documentation section when it is not. :func:`check_scene` also
loads it, rebuilds the run's initial state (dataset scene plus the recorded 4x4 transform) and compares the
geometry fingerprint with the recorded one. Runs on other scenes are not checked here.

A sample may hold ``expected.json``: the benchmark's reference answer and the verdict of the recorded answer under
the benchmark's standard metric. It is for people (the replay page, the GUI's outcome panel and the docs) and is
never part of an agent's input. ``sample.json`` describes the sample (benchmark, original item id, ScanNet scan).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

#: Where the documentation explains how to get ScanNet and point the harness at it.
SCANNET_DOCS = "docs/DATA.md, section 'ScanNet'"
SCANNET_ADAPTERS = ("scannet", "scannet_neutral")
EXPECTED_FILE = "expected.json"
SAMPLE_FILE = "sample.json"


def _manifest(run_dir: str | Path) -> dict[str, Any]:
    try:
        return json.loads((Path(run_dir) / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def run_scene(run_dir: str | Path) -> tuple[str, str] | None:
    """``(adapter, scene)`` of a run's recorded scene (``("scannet_neutral", "scene-0123456789")``), or None."""
    sid = str((_manifest(run_dir).get("scene") or {}).get("scene_id") or "")
    adapter, sep, scene = sid.partition(":")
    return (adapter, scene) if sep and adapter and scene else None


def scannet_scan(adapter: str, scene: str) -> str | None:
    """The ScanNet scan id (``scene0011_00``) behind a ``scannet`` or ``scannet_neutral`` scene, else None."""
    if adapter == "scannet":
        return scene
    if adapter == "scannet_neutral":
        from pcharness.data.scannet import scan_of_neutral

        try:
            return scan_of_neutral(scene)
        except (KeyError, ValueError):
            return None
    return None


def scene_problem(run_dir: str | Path, profile: str | None = None) -> str | None:
    """Why the run's dataset scene cannot be loaded on this machine, or None (present, or not a ScanNet scene).
    Only checks that the scan's ``_vh_clean_2.ply`` exists under the configured ScanNet root; loads nothing."""
    ref = run_scene(run_dir)
    if ref is None or ref[0] not in SCANNET_ADAPTERS:
        return None
    adapter, scene = ref
    scan = scannet_scan(adapter, scene)
    label = f"{adapter}:{scene}"
    if scan is None:
        return f"the run's scene {label} is not a ScanNet v2 scan this harness knows"
    from pcharness.data import roots

    try:
        r = roots(profile)
        root = r["scannet_scans"]
    except (KeyError, OSError, ValueError) as e:
        return (f"this run needs ScanNet scan {scan} (scene {label}), but no ScanNet root is configured ({e}); "
                f"see {SCANNET_DOCS}")
    ply = root / scan / f"{scan}_vh_clean_2.ply"
    if ply.is_file():
        return None
    return (f"this run needs ScanNet scan {scan} (scene {label}), which is not on this machine: {ply} not found "
            f"(data profile {r.profile!r}). Download ScanNet v2 and set scannet_scans in configs/data.local.yaml; "
            f"see {SCANNET_DOCS}.")


def check_scene(run_dir: str | Path, profile: str | None = None) -> tuple[bool, str | None]:
    """``(ok, note)``. For a ScanNet run: ``(False, reason)`` when the scan is missing (:func:`scene_problem`) or
    fails to load; else the scene is loaded, the run's initial state rebuilt from it and the geometry fingerprint
    compared, ``(True, note)`` with a mismatch warning in ``note`` if any. Other runs: ``(True, None)``, unchecked."""
    problem = scene_problem(run_dir, profile)
    if problem:
        return False, problem
    ref = run_scene(run_dir)
    if ref is None or ref[0] not in SCANNET_ADAPTERS:
        return True, None
    from pcharness.data import load_scene
    from pcharness.scene.transform import reconstruct_initial

    man = _manifest(run_dir)
    try:
        scene = load_scene(ref[0], ref[1], profile=profile)
    except (OSError, KeyError, ValueError) as e:
        return False, f"could not load the run's scene {ref[0]}:{ref[1]}: {e}"
    _, warning = reconstruct_initial(scene, man, (man.get("scene") or {}).get("geometry_fingerprint"))
    scan = scannet_scan(*ref)
    if warning:
        return True, f"scene {ref[0]}:{ref[1]} (ScanNet {scan}): {warning}"
    return True, f"scene {ref[0]}:{ref[1]} loaded from ScanNet {scan}; geometry matches the recording"


@lru_cache(maxsize=32)
def _expected(path: str, mtime: float) -> dict[str, Any] | None:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def load_expected(run_dir: str | Path | None) -> dict[str, Any] | None:
    """The sample's ``expected.json`` (reference answer and verdict; display only), or None."""
    if run_dir is None:
        return None
    p = Path(run_dir) / EXPECTED_FILE
    try:
        mtime = p.stat().st_mtime
    except OSError:
        return None
    return _expected(str(p.resolve()), mtime)


def expected_verdict(run_dir: str | Path | None) -> tuple[str, bool | None] | None:
    """``(text, correct)`` of a sample's recorded answer under the benchmark's metric (``correct`` None when the
    metric has no per-item verdict), or None when the run has no ``expected.json``."""
    d = load_expected(run_dir)
    if not d:
        return None
    text = str(d.get("verdict_text") or "").strip()
    if not text:
        return None
    ok = (d.get("verdict") or {}).get("correct")
    return text, (bool(ok) if ok is not None else None)


__all__ = ["SCANNET_DOCS", "check_scene", "expected_verdict", "load_expected", "run_scene", "scannet_scan",
           "scene_problem"]
