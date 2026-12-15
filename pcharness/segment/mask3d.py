"""Mask3D instance masks for the harness: cache, worker runner and the ``pch-mask3d/1`` reader.

Runs in the ``pcharness`` env and never imports torch. Mask3D itself runs in the separate conda env
``pcharness-mask3d`` through the standalone worker ``pcharness/segment/mask3d_worker.py`` (a subprocess), and its
output is cached per checkpoint and plain-scene geometry fingerprint::

    outputs/cache/mask3d/<checkpoint_id>/<geometry_fingerprint>.npz

```python
from pcharness.segment import mask3d
ok, why = mask3d.available("scannet200_val")       # env, Mask3D source and checkpoint present?
path = mask3d.ensure_masks(store, "scannet200_val")  # cache hit, or run the worker (GPU) and cache the result
ms = mask3d.load_masks(path)                         # validated MaskSet; ms.mask(k) -> canonical point IDs
p = mask3d.lookup(store, "scannet200_val")           # cache only: Path or None (never runs anything)
```

- The key is the fingerprint of the **plain loaded scene** (identity transform, every point active, rev 0):
  :func:`plain_fingerprint`. For a ``~rigid`` run, pass the dataset scene (not the transformed one); point IDs are
  unchanged by a rigid transform, so the masks apply as they are (no separate masks).
- ``indices`` are canonical point IDs of that loaded scene: the worker returns row indices into the points it was
  given, and the runner gives it the scene's points in canonical-ID order, so the two coincide.
- No GT is read here; the inputs are positions and colours only.
- Environment overrides: ``PCH_MASK3D_ENV`` is reserved for enabling the GPU smoke test;
  ``PCH_MASK3D_ENV_NAME`` (conda env name), ``PCH_MASK3D_CACHE`` (cache root), ``PCH_MASK3D_CKPT_DIR`` and
  ``PCH_MASK3D_ROOT`` (checkpoints and Mask3D source; read by the worker too), ``PCH_MASK3D_GPU`` (the
  ``CUDA_VISIBLE_DEVICES`` value given to the worker, default ``0``).
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from pcharness.segment import mask3d_worker as _worker

FORMAT = _worker.FORMAT
MASK3D_COMMIT = _worker.MASK3D_COMMIT
#: Checkpoint registry shared with the worker (id -> file, label space, default ``score_min``, ...).
CHECKPOINTS: dict[str, dict[str, Any]] = _worker.CHECKPOINTS
REPO_ROOT = Path(__file__).resolve().parents[2]
WORKER = Path(_worker.__file__).resolve()
ENV_NAME = os.environ.get("PCH_MASK3D_ENV_NAME", "pcharness-mask3d")
DEFAULT_TIMEOUT_S = 1800.0
META_KEYS = ("format", "checkpoint_id", "mask3d_commit", "config", "scene_id", "n_points", "geometry_fingerprint",
             "label_names", "score_min", "created", "runtime_s")


def cache_root() -> Path:
    """``outputs/cache/mask3d`` under the repository, or ``$PCH_MASK3D_CACHE``."""
    return Path(os.environ.get("PCH_MASK3D_CACHE", REPO_ROOT / "outputs" / "cache" / "mask3d"))


def checkpoint_dir() -> Path:
    """Directory of the checkpoint files (``outputs/models/mask3d`` or ``$PCH_MASK3D_CKPT_DIR``)."""
    return Path(os.environ.get("PCH_MASK3D_CKPT_DIR", REPO_ROOT / "outputs" / "models" / "mask3d"))


def mask3d_root() -> Path:
    """Mask3D source checkout (``third_party/Mask3D`` or ``$PCH_MASK3D_ROOT``)."""
    return Path(os.environ.get("PCH_MASK3D_ROOT", REPO_ROOT / "third_party" / "Mask3D"))


class Mask3DError(RuntimeError):
    """A Mask3D request failed. ``code``: ``UNAVAILABLE`` (env, source or checkpoint missing; unknown checkpoint;
    no checkpoint for the scene under the policy), ``TIMEOUT``, ``WORKER_FAILED`` (non-zero exit; ``stderr`` holds
    its tail) or ``INVALID_OUTPUT`` (a mask file failed validation, is missing, or does not fit the scene; also
    raised for a corrupt cache entry, which is never silently recomputed)."""

    def __init__(self, code: str, message: str, stderr: str = "") -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.stderr = stderr


# ---------------------------------------------------------------------------------------------------- policy

#: Per-scene checkpoint policies. ``heldout_area`` (the default): every scene gets the checkpoint that never saw it
#: in training: ScanNet -> ``scannet200_val`` (trained on ScanNet train), S3DIS ``Area_k/*`` -> ``s3dis_area{k}``
#: (trained on the other five areas); any other dataset has none (``UNAVAILABLE``).
POLICIES = ("heldout_area",)
DEFAULT_POLICY = "heldout_area"


def checkpoint_for(scene: Any, policy: str | None = None) -> str:
    """The checkpoint id a scene uses under ``policy`` (default :data:`DEFAULT_POLICY`).

    ``scene``: a ``LoadedScene``/``SceneStore`` or its ``scene_id`` string ``"<adapter>:<dataset id>"`` (e.g.
    ``"s3dis:Area_3/office_2"``). ``policy``: a name from :data:`POLICIES`, or an explicit checkpoint id (forced
    for every scene; any valid cache directory name, so fixtures may use their own ids). Raises
    :class:`Mask3DError` (``UNAVAILABLE``) when the policy has no checkpoint for the scene (e.g. Structured3D,
    synthetic fixtures)."""
    pol = policy or DEFAULT_POLICY
    sid = scene if isinstance(scene, str) else str(getattr(_scene_of(scene), "scene_id", ""))
    if pol not in POLICIES:
        cache_path(pol, "x")  # validates the id (no "/", no leading dot)
        return pol
    adapter, _, ds_id = sid.partition(":")
    if adapter in ("scannet", "scannet_neutral"):  # ScanNet scans (scan ids or neutral ids)
        return "scannet200_val"
    if adapter == "s3dis":
        area = ds_id.split("/", 1)[0]
        if area.startswith("Area_") and area[5:] in {"1", "2", "3", "4", "5", "6"}:
            return f"s3dis_area{area[5:]}"
    raise Mask3DError("UNAVAILABLE", f"no Mask3D checkpoint for {sid or '?'} under policy {pol!r} (held-out "
                                     f"checkpoints exist for ScanNet and S3DIS Area_1..6 only)")


# ---------------------------------------------------------------------------------------------------- mask file


@dataclass(frozen=True, eq=False)
class MaskSet:
    """A validated ``pch-mask3d/1`` file. Arrays are read-only.

    - ``indptr``: int64[K+1] CSR row pointers, one row per mask, rows sorted by score (descending).
    - ``indices``: int64[nnz] canonical point IDs of the plain loaded scene, sorted and unique within a row.
    - ``scores``: float32[K] mask confidence in [0, 1] (Mask3D class probability x mean mask probability).
    - ``labels``: int32[K] index into ``meta["label_names"]`` (the checkpoint's predicted class: model output, not GT).
    - ``meta``: the JSON header (keys :data:`META_KEYS`).
    - ``path``: the file it was read from (None for in-memory sets, :func:`from_arrays`).
    """

    indptr: np.ndarray
    indices: np.ndarray
    scores: np.ndarray
    labels: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None

    @property
    def n_masks(self) -> int:
        """Number of masks ``K``."""
        return int(len(self.scores))

    @property
    def n_points(self) -> int:
        """Point count of the scene the masks belong to."""
        return int(self.meta["n_points"])

    @property
    def checkpoint_id(self) -> str:
        return str(self.meta["checkpoint_id"])

    @property
    def geometry_fingerprint(self) -> str:
        return str(self.meta["geometry_fingerprint"])

    @property
    def label_names(self) -> list[str]:
        return list(self.meta["label_names"])

    @property
    def score_min(self) -> float:
        """The worker's score threshold: every stored mask has ``score >= score_min``."""
        return float(self.meta["score_min"])

    def mask(self, k: int) -> np.ndarray:
        """Point IDs of mask ``k`` (0-based row; sorted int64, read-only view)."""
        if not 0 <= k < self.n_masks:
            raise IndexError(f"mask {k} out of range 0..{self.n_masks - 1}")
        return self.indices[self.indptr[k]:self.indptr[k + 1]]

    def label_name(self, k: int) -> str:
        """Predicted class name of mask ``k`` (a model prediction; the proposal layer decides whether the
        agent may see it)."""
        return self.label_names[int(self.labels[k])]

    def above(self, score_min: float) -> list[int]:
        """Rows with ``score >= score_min``, in stored (score-descending) order."""
        return [k for k in range(self.n_masks) if float(self.scores[k]) >= score_min]

    def digest(self) -> str:
        """sha256 over the memberships, scores and labels (content identity; proposal-set cache keys and
        ``run.json`` ``config.mask3d.content_sha256``)."""
        import hashlib

        h = hashlib.sha256()
        for a, dt in ((self.indptr, "<i8"), (self.indices, "<i8"), (self.scores, "<f4"), (self.labels, "<i4")):
            h.update(np.ascontiguousarray(a, dtype=dt).tobytes())
            h.update(b"|")
        return h.hexdigest()


def _ro(a: np.ndarray) -> np.ndarray:
    a = np.array(a, copy=True)
    a.flags.writeable = False
    return a


def validate(indptr: np.ndarray, indices: np.ndarray, scores: np.ndarray, labels: np.ndarray, meta: dict[str, Any],
             *, n_points: int | None = None, geometry_fingerprint: str | None = None,
             checkpoint_id: str | None = None) -> None:
    """Raise :class:`Mask3DError` (``INVALID_OUTPUT``) unless the arrays and meta form a valid ``pch-mask3d/1``
    file: shapes and dtypes, ``indptr`` starting at 0, non-decreasing and ending at ``nnz``, IDs in
    ``[0, n_points)`` and unique-sorted within each row, finite scores sorted descending, labels indexing
    ``label_names``, the meta keys, and (when given) the expected point count, fingerprint and checkpoint."""
    def bad(msg: str) -> Mask3DError:
        return Mask3DError("INVALID_OUTPUT", msg)

    if not isinstance(meta, dict) or meta.get("format") != FORMAT:
        raise bad(f"meta.format must be {FORMAT!r}, got {meta.get('format') if isinstance(meta, dict) else meta!r}")
    missing = [k for k in META_KEYS if k not in meta]
    if missing:
        raise bad(f"meta is missing {missing}")
    for name, a, kind in (("indptr", indptr, "i"), ("indices", indices, "i"), ("scores", scores, "f"),
                          ("labels", labels, "i")):
        if a.ndim != 1 or a.dtype.kind != kind:
            raise bad(f"{name} must be a 1-D {'integer' if kind == 'i' else 'float'} array, got {a.dtype} {a.shape}")
    k = len(scores)
    if len(indptr) != k + 1 or len(labels) != k:
        raise bad(f"shape mismatch: indptr {indptr.shape}, scores {scores.shape}, labels {labels.shape}")
    if indptr[0] != 0 or indptr[-1] != len(indices) or np.any(np.diff(indptr) < 0):
        raise bad("indptr must start at 0, be non-decreasing and end at len(indices)")
    npts = int(meta["n_points"])
    if n_points is not None and npts != int(n_points):
        raise bad(f"n_points {npts} != scene's {n_points}")
    if len(indices) and (indices.min() < 0 or indices.max() >= npts):
        raise bad(f"point IDs out of range [0, {npts})")
    if len(indices) > 1:
        step = np.diff(indices)
        row_start = np.zeros(len(indices), bool)
        row_start[indptr[1:-1][indptr[1:-1] < len(indices)]] = True
        if np.any((step <= 0) & ~row_start[1:]):
            raise bad("point IDs must be sorted and unique within each mask")
    if not np.all(np.isfinite(scores)) or np.any(np.diff(scores) > 0):
        raise bad("scores must be finite and sorted in descending order")
    names = meta["label_names"]
    if len(labels) and (labels.min() < 0 or labels.max() >= len(names)):
        raise bad("labels must index meta.label_names")
    if geometry_fingerprint is not None and meta["geometry_fingerprint"] != geometry_fingerprint:
        raise bad(f"geometry_fingerprint {str(meta['geometry_fingerprint'])[:12]}... does not match the scene's "
                  f"{geometry_fingerprint[:12]}...")
    if checkpoint_id is not None and meta["checkpoint_id"] != checkpoint_id:
        raise bad(f"checkpoint_id {meta['checkpoint_id']!r} != requested {checkpoint_id!r}")


ARRAY_KEYS = ("indptr", "indices", "scores", "labels", "__meta__")


def from_arrays(arrays: Any, *, n_points: int | None = None, geometry_fingerprint: str | None = None,
                checkpoint_id: str | None = None, path: str | os.PathLike | None = None) -> MaskSet:
    """A validated :class:`MaskSet` from the five arrays of the shared interface (a mapping, e.g. an open ``npz``).
    Raises :class:`Mask3DError` (``INVALID_OUTPUT``): missing arrays, a ``__meta__`` that is not a JSON object
    string, or anything :func:`validate` rejects."""
    missing = [k for k in ARRAY_KEYS if k not in arrays]
    if missing:
        raise Mask3DError("INVALID_OUTPUT", f"mask file {path or '(in memory)'} is missing arrays {missing}")
    a = {k: np.asarray(arrays[k]) for k in ARRAY_KEYS}
    try:
        meta = json.loads(str(a["__meta__"]))
    except (TypeError, ValueError) as e:
        raise Mask3DError("INVALID_OUTPUT", f"mask file {path or '(in memory)'}: __meta__ is not JSON ({e})") from None
    validate(a["indptr"], a["indices"], a["scores"], a["labels"], meta, n_points=n_points,
             geometry_fingerprint=geometry_fingerprint, checkpoint_id=checkpoint_id)
    return MaskSet(indptr=_ro(a["indptr"].astype(np.int64)), indices=_ro(a["indices"].astype(np.int64)),
                   scores=_ro(a["scores"].astype(np.float32)), labels=_ro(a["labels"].astype(np.int32)),
                   meta=meta, path=None if path is None else Path(path))


def load_masks(path: str | os.PathLike, *, n_points: int | None = None, geometry_fingerprint: str | None = None,
               checkpoint_id: str | None = None) -> MaskSet:
    """Read and :func:`validate` a ``pch-mask3d/1`` file (``allow_pickle=False``; :func:`from_arrays`). Raises
    :class:`Mask3DError` (``INVALID_OUTPUT``) for a missing, unreadable or invalid file. This is the one reader of
    mask files in the harness (the ``mask3d`` proposal scale and the GUI replay use it too)."""
    if not Path(path).is_file():
        raise Mask3DError("INVALID_OUTPUT", f"no mask file {path}")
    try:
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: np.asarray(z[k]) for k in ARRAY_KEYS if k in z.files}
    except (OSError, ValueError, zipfile.BadZipFile) as e:  # corrupt zip, pickled object arrays, ...
        raise Mask3DError("INVALID_OUTPUT", f"cannot read mask file {path}: {e}") from None
    return from_arrays(arrays, n_points=n_points, geometry_fingerprint=geometry_fingerprint,
                       checkpoint_id=checkpoint_id, path=path)


def write_masks(path: str | os.PathLike, masks: Sequence[np.ndarray], scores: Sequence[float],
                labels: Sequence[int], meta: dict[str, Any]) -> Path:
    """Write a ``pch-mask3d/1`` file atomically from per-mask point-ID arrays (for fixtures, fakes and tools).
    Masks are reordered by score (descending, stable), IDs sorted and de-duplicated; ``meta`` must hold every key of
    :data:`META_KEYS` (``format`` is filled in). The result is validated before it is written."""
    order = sorted(range(len(scores)), key=lambda i: -float(scores[i]))
    rows = [np.unique(np.asarray(masks[i], np.int64)) for i in order]
    lens = np.array([len(r) for r in rows], np.int64)
    indptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    indices = np.concatenate(rows).astype(np.int64) if rows else np.zeros(0, np.int64)
    sc = np.array([scores[i] for i in order], np.float32)
    lb = np.array([labels[i] for i in order], np.int32)
    meta = {**meta, "format": FORMAT}
    validate(indptr, indices, sc, lb, meta)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".npz", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, indptr=indptr, indices=indices, scores=sc, labels=lb,
                     __meta__=np.array(json.dumps(meta, sort_keys=True)))
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


# ---------------------------------------------------------------------------------------------------- cache


def _scene_of(scene_or_store: Any) -> Any:
    """The ``LoadedScene`` of a ``SceneStore`` (``.scene``), or the argument itself."""
    return scene_or_store.scene if hasattr(scene_or_store, "scene") and hasattr(scene_or_store, "commit") \
        else scene_or_store


def plain_fingerprint(scene_or_store: Any) -> str:
    """``geometry_fingerprint`` of the scene as loaded (every point active), the cache key. For a ``SceneStore`` this
    is its scene's rev-0 value, whatever edits were committed since."""
    from pcharness.scene.store import compute_fingerprint

    sc = _scene_of(scene_or_store)
    return compute_fingerprint(np.asarray(sc.xyz), np.ones(len(sc.xyz), dtype=bool))


def cache_path(checkpoint_id: str, geometry_fingerprint: str, root: str | os.PathLike | None = None) -> Path:
    """``<root>/<checkpoint_id>/<geometry_fingerprint>.npz`` (root defaults to :func:`cache_root`)."""
    if not checkpoint_id or "/" in checkpoint_id or checkpoint_id.startswith("."):
        raise ValueError(f"bad checkpoint id {checkpoint_id!r}")
    return Path(root or cache_root()) / checkpoint_id / f"{geometry_fingerprint}.npz"


def lookup(scene_or_fp: Any, checkpoint_id: str, root: str | os.PathLike | None = None) -> Path | None:
    """Cache-only lookup: the mask file for a scene (``LoadedScene``/``SceneStore``) or a fingerprint string, or None.
    Never starts the worker; works without the Mask3D env (e.g. on a machine with packed masks only)."""
    fp = scene_or_fp if isinstance(scene_or_fp, str) else plain_fingerprint(scene_or_fp)
    p = cache_path(checkpoint_id, fp, root)
    return p if p.is_file() else None


# ---------------------------------------------------------------------------------------------------- env


def env_python(env_name: str | None = None) -> Path | None:
    """The ``python`` of conda env ``env_name`` (default :data:`ENV_NAME`), found under the conda base of
    ``$CONDA_EXE``, ``$CONDA_PREFIX`` or ``conda`` on PATH; None if absent. No subprocess."""
    name = env_name or ENV_NAME
    bases = []
    for var in ("CONDA_EXE", "_CONDA_EXE"):
        if os.environ.get(var):
            bases.append(Path(os.environ[var]).resolve().parents[1])
    if os.environ.get("CONDA_PREFIX"):
        pre = Path(os.environ["CONDA_PREFIX"])
        bases.append(pre.parents[1] if pre.parent.name == "envs" else pre)
    exe = shutil.which("conda")
    if exe:
        bases.append(Path(exe).resolve().parents[1])
    for b in dict.fromkeys(bases):
        py = b / "envs" / name / "bin" / "python"
        if py.is_file():
            return py
    return None


def available(checkpoint_id: str = "scannet200_val", env_name: str | None = None) -> tuple[bool, str]:
    """Can :func:`ensure_masks` compute new masks here? ``(True, "ok")`` or ``(False, reason)`` when the checkpoint
    id is unknown, the conda env, the Mask3D source or the checkpoint file is missing. Cheap (file checks only);
    says nothing about cached files (see :func:`lookup`)."""
    ck = CHECKPOINTS.get(checkpoint_id)
    if ck is None:
        return False, f"unknown Mask3D checkpoint {checkpoint_id!r} (known: {', '.join(sorted(CHECKPOINTS))})"
    name = env_name or ENV_NAME
    if env_python(name) is None:
        return False, f"conda env {name!r} not found (see envs/mask3d/README.md)"
    if not (mask3d_root() / "models" / "mask3d.py").is_file():
        return False, f"Mask3D source missing at {mask3d_root()} (envs/mask3d/fetch.sh)"
    ckpt = checkpoint_dir() / ck["file"]
    if not ckpt.is_file():
        return False, f"checkpoint {checkpoint_id!r} missing at {ckpt} (envs/mask3d/fetch.sh)"
    return True, "ok"


# ---------------------------------------------------------------------------------------------------- runner


def _run(cmd: list[str], env: dict[str, str], timeout_s: float, cwd: Path) -> tuple[int, str, str]:
    """Run ``cmd`` in its own process group; on timeout kill the whole group (``conda run`` spawns a child)."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, cwd=cwd,
                            start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = proc.communicate()
        raise Mask3DError("TIMEOUT", f"Mask3D worker exceeded {timeout_s:.0f} s", stderr=(err or "")[-4000:]) from None
    return proc.returncode, out or "", err or ""


def ensure_masks(scene_or_store: Any, checkpoint_id: str, *, timeout_s: float = DEFAULT_TIMEOUT_S,
                 score_min: float | None = None, max_masks: int = 100, min_voxels: int | None = None,
                 nms_iou: float | None = None, cache: str | os.PathLike | None = None,
                 python_cmd: Sequence[str] | None = None, worker: str | os.PathLike | None = None,
                 env_name: str | None = None, gpu: str | None = None) -> Path:
    """Path of the cached ``pch-mask3d/1`` file for the plain scene of ``scene_or_store`` (a ``SceneStore`` or a
    ``LoadedScene``), computing it on a miss.

    - Hit: ``<cache>/<checkpoint_id>/<fingerprint>.npz`` exists; it is validated against the scene (point count,
      fingerprint, checkpoint) and returned. A corrupt entry raises ``INVALID_OUTPUT`` (delete it to recompute).
    - Miss: checks :func:`available` (``UNAVAILABLE`` otherwise), writes the scene's points (canonical-ID order,
      xyz float32 in metres in the scene's frame, rgb uint8 or mid-grey when the scene has no colour) to a temp dir
      under ``outputs/tmp/mask3d/``, runs ``conda run -n <env> python -I mask3d_worker.py ...`` (or
      ``python_cmd + [worker]``, for tests) with ``CUDA_VISIBLE_DEVICES=gpu`` (default ``$PCH_MASK3D_GPU`` or ``0``)
      and ``timeout_s``, validates the result and moves it into the cache atomically. A file lock serialises
      concurrent computations of the same entry. Errors: ``TIMEOUT``, ``WORKER_FAILED`` (with the stderr tail),
      ``INVALID_OUTPUT``.

    ``score_min``, ``min_voxels``, ``nms_iou`` (default: the checkpoint's, see :data:`CHECKPOINTS`) and
    ``max_masks`` are passed to the worker; a cached entry is reused whatever values produced it (its ``meta`` and
    ``meta["config"]`` record them), so use a separate ``cache`` root for non-default settings.
    """
    from filelock import FileLock

    sc = _scene_of(scene_or_store)
    fp = plain_fingerprint(sc)
    n = len(sc.xyz)
    path = cache_path(checkpoint_id, fp, cache)
    if path.is_file():
        load_masks(path, n_points=n, geometry_fingerprint=fp, checkpoint_id=checkpoint_id)
        return path
    custom = python_cmd is not None
    if not custom:
        ok, why = available(checkpoint_id, env_name)
        if not ok:
            raise Mask3DError("UNAVAILABLE", why)
    elif checkpoint_id not in CHECKPOINTS:
        raise Mask3DError("UNAVAILABLE", f"unknown Mask3D checkpoint {checkpoint_id!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock"):
        if path.is_file():  # computed by another process while we waited
            load_masks(path, n_points=n, geometry_fingerprint=fp, checkpoint_id=checkpoint_id)
            return path
        tmp_root = REPO_ROOT / "outputs" / "tmp" / "mask3d"
        tmp_root.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix="run_", dir=tmp_root))
        try:
            rgb = sc.rgb if getattr(sc, "rgb", None) is not None else np.full((n, 3), 128, np.uint8)
            inp, out = tmp / "scene.npz", tmp / "masks.npz"
            np.savez(inp, xyz=np.asarray(sc.xyz, np.float32), rgb=np.asarray(rgb, np.uint8),
                     scene_id=np.array(str(getattr(sc, "scene_id", ""))), geometry_fingerprint=np.array(fp))
            if custom:
                prefix = list(python_cmd)
            else:  # `conda run` as specified; the env's python directly when no conda executable is on hand
                conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
                prefix = ([conda, "run", "-n", env_name or ENV_NAME, "python", "-I"] if conda
                          else [str(env_python(env_name)), "-I"])
            cmd = prefix + [str(worker or WORKER), "--in", str(inp), "--out", str(out), "--checkpoint", checkpoint_id,
                            "--max-masks", str(int(max_masks))]
            if score_min is not None:
                cmd += ["--score-min", repr(float(score_min))]
            if min_voxels is not None:
                cmd += ["--min-voxels", str(int(min_voxels))]
            if nms_iou is not None:
                cmd += ["--nms-iou", repr(float(nms_iou))]
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = gpu if gpu is not None else os.environ.get("PCH_MASK3D_GPU", "0")
            env.setdefault("OMP_NUM_THREADS", "8")
            t0 = time.time()
            code, _, err = _run(cmd, env, timeout_s, cwd=REPO_ROOT)
            if code != 0:
                tail = err[-4000:]
                raise Mask3DError("WORKER_FAILED", f"Mask3D worker exited with {code} after {time.time() - t0:.0f} s: "
                                  f"{tail.strip().splitlines()[-1] if tail.strip() else 'no stderr'}", stderr=tail)
            if not out.is_file():
                raise Mask3DError("INVALID_OUTPUT", "Mask3D worker exited 0 but wrote no output file", stderr=err[-4000:])
            load_masks(out, n_points=n, geometry_fingerprint=fp, checkpoint_id=checkpoint_id)
            fd, staged = tempfile.mkstemp(prefix=".tmp_", suffix=".npz", dir=path.parent)
            os.close(fd)
            try:
                shutil.copyfile(out, staged)
                os.replace(staged, path)
            except BaseException:
                if os.path.exists(staged):
                    os.unlink(staged)
                raise
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return path


__all__ = ["CHECKPOINTS", "DEFAULT_POLICY", "FORMAT", "MASK3D_COMMIT", "META_KEYS", "POLICIES", "Mask3DError",
           "MaskSet", "available", "cache_path", "cache_root", "checkpoint_dir", "checkpoint_for", "ensure_masks",
           "env_python", "from_arrays", "load_masks", "lookup", "mask3d_root", "plain_fingerprint", "validate",
           "write_masks"]
