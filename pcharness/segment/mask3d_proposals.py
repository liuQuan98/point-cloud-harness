"""Mask3D instance masks as a proposal source (``candidate.propose scale:"mask3d"``).

This module turns a validated mask file into candidate memberships of the current scene state. It never runs Mask3D and
holds no file reader of its own: :mod:`pcharness.segment.mask3d` is the one reader
(:func:`~pcharness.segment.mask3d.load_masks`, :func:`~pcharness.segment.mask3d.lookup`) and owns computing a missing
file (:func:`~pcharness.segment.mask3d.ensure_masks`, the worker in its own conda env).

Mask file ``<cache_root>/<checkpoint_id>/<geometry_fingerprint>.npz``: the ``pch-mask3d/1`` format (CSR rows sorted by
score, canonical point IDs of the plain loaded dataset scene, ``scores``, ``labels`` into ``meta.label_names``, the JSON
``__meta__``); validated on load (shapes, sorted rows and scores, IDs in range, point count, fingerprint, checkpoint).

Checkpoint: chosen per scene by a policy (:func:`pcharness.segment.mask3d.checkpoint_for`; default
``heldout_area``: ScanNet -> ``scannet200_val``, S3DIS ``Area_k`` -> ``s3dis_area{k}``, the checkpoint that never saw
the scene) or forced with an explicit checkpoint id.

Runtime input rule: the masks are computed by a learned model from xyz/rgb only, so they are an allowed proposal source.
Dataset labels never enter. The predicted class names (``label_names``) reach the agent **only** in the ``labels``
condition; the tool layer enforces that (:class:`Mask3DSource.mode`).

Rigid reuse: the cache key is the fingerprint of the *plain* dataset scene (identity transform). A ``~rigid`` run
keeps every point ID, so the masks apply unchanged; ID-changing scene interventions map through their ``id_map``
(``id_map[dataset_id] -> run id`` or -1 when deleted); added points are in no mask.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pcharness.contracts import canonical_json
from pcharness.segment import mask3d as _m3d
from pcharness.segment.mask3d import FORMAT, Mask3DError, MaskSet

#: Proposal-set ``algorithm`` recorded in meta and in the cache key.
ALGORITHM = "mask3d"
#: Version of this module's candidate construction (bump when the mapping rule changes).
VERSION = "1.0.0"
#: The proposal conditions.
MODES = ("off", "masks", "labels")


# ------------------------------------------------------------------------------------------------ candidates

@dataclass(frozen=True)
class Mask3DCandidates:
    """Mask3D candidates mapped to one scene state.

    - ``candidates``: ``{k: sorted int64 run point IDs}``, ``k`` = 1.. in score order (descending), only masks with
      ``score >= score_min`` that keep at least one active point (inside ``region`` if given);
    - ``rows``/``scores``/``label_idx``: per ``k``, the mask row in the file, its score and its label index;
    - ``primary``: every ``k``, ordered by membership size descending, so a smaller (usually nested) mask owns the
      pixels it shares with a larger one when marks are chosen (masks may overlap; a merged mask then shows only
      its remainder, and stays reachable by handle);
    - ``n_masks``, ``n_below``: masks in the file, masks under the threshold; ``n_dropped``: masks above it left
      with no active point (deleted, or outside the region);
    - ``cache_key``: sha256 over the algorithm, file content, checkpoint, threshold, region, the state's
      geometry fingerprint and the id map.
    """

    candidates: dict[int, np.ndarray]
    rows: dict[int, int]
    scores: dict[int, float]
    label_idx: dict[int, int]
    primary: tuple[int, ...]
    score_min: float
    n_masks: int
    n_below: int
    n_dropped: int
    cache_key: str


def _id_map_digest(id_map: np.ndarray | None) -> str | None:
    if id_map is None:
        return None
    return hashlib.sha256(np.ascontiguousarray(id_map, dtype="<i8").tobytes()).hexdigest()


def mask3d_candidates(masks: MaskSet, state: Any, *, score_min: float | None = None,
                      region_mask: np.ndarray | None = None, region_key: Any = None,
                      id_map: np.ndarray | None = None) -> Mask3DCandidates:
    """Map the masks onto ``state`` (a ``SceneState``; read only).

    ``masks``: a validated :class:`~pcharness.segment.mask3d.MaskSet` (rows already in score order). Each mask row
    (dataset IDs) goes through ``id_map`` when given (``-1`` = deleted, dropped), then is intersected with
    ``state.active`` and with ``region_mask`` (bool[N] over run IDs) when given. Masks under ``score_min`` (default:
    the file's ``meta.score_min``) are skipped; ``score >= score_min`` is kept. Deterministic. Raises
    :class:`~pcharness.segment.mask3d.Mask3DError` (``INVALID_OUTPUT``) when the masks do not fit the scene or the
    id map."""
    thr = masks.score_min if score_min is None else float(score_min)
    active = np.asarray(state.active, dtype=bool)
    n = active.size
    if id_map is not None:
        id_map = np.asarray(id_map, dtype=np.int64)
        if masks.indices.size and int(masks.indices.max()) >= id_map.size:
            raise Mask3DError("INVALID_OUTPUT", f"mask IDs reach {int(masks.indices.max())} but the id map covers "
                                                f"{id_map.size} points")
    cands: dict[int, np.ndarray] = {}
    rows: dict[int, int] = {}
    scores: dict[int, float] = {}
    lab: dict[int, int] = {}
    n_below = n_dropped = 0
    k = 0
    for r in range(masks.n_masks):  # validated: rows are sorted by score, descending
        s = float(masks.scores[r])
        if s < thr:
            n_below += 1
            continue
        ids = masks.mask(r)
        if id_map is not None:
            ids = id_map[ids]
            ids = ids[ids >= 0]
        if ids.size and int(ids.max()) >= n:
            raise Mask3DError("INVALID_OUTPUT", f"mask {r} has point IDs beyond the scene ({n} points)")
        ids = np.unique(ids)
        ids = ids[active[ids]]
        if region_mask is not None:
            ids = ids[np.asarray(region_mask, dtype=bool)[ids]]
        if ids.size == 0:
            n_dropped += 1
            continue
        k += 1
        ids = np.ascontiguousarray(ids, dtype=np.int64)
        ids.flags.writeable = False
        cands[k], rows[k], scores[k], lab[k] = ids, r, s, int(masks.labels[r])
    primary = tuple(sorted(cands, key=lambda j: (-cands[j].size, j)))
    doc = {"algorithm": ALGORITHM, "version": VERSION, "format": FORMAT, "checkpoint_id": masks.checkpoint_id,
           "mask_fingerprint": masks.geometry_fingerprint, "content": masks.digest(), "score_min": thr,
           "region": region_key, "geometry_fingerprint": str(getattr(state, "geometry_fingerprint", "")),
           "id_map": _id_map_digest(id_map)}
    key = hashlib.sha256(canonical_json(doc).encode("ascii")).hexdigest()
    return Mask3DCandidates(cands, rows, scores, lab, primary, thr, masks.n_masks, n_below, n_dropped, key)


# ------------------------------------------------------------------------------------------------ run source

@dataclass
class Mask3DSource:
    """What a run's tool layer knows about Mask3D (handed to ``ToolRegistry(mask3d=...)``).

    - ``mode``: ``"off"`` | ``"masks"`` (masks and scores reach the agent) | ``"labels"`` (also the predicted
      class names);
    - ``masks``: the validated :class:`~pcharness.segment.mask3d.MaskSet` of the plain dataset scene, or None with
      ``reason`` saying why (no checkpoint for the scene, missing cache, bad file, no env);
    - ``id_map``: dataset ID -> run ID (-1 deleted) for ID-changing scene interventions; None = identity (clean
      and ``~rigid`` runs);
    - ``score_min``: threshold override (None: the file's ``meta.score_min``);
    - ``policy``: the checkpoint policy or forced checkpoint id the checkpoint was resolved from;
      ``checkpoint_id``: the resolved checkpoint (None when the policy has none for the scene).

    :attr:`available` is True only with a mode other than ``off`` and masks loaded; the prompt offers the scale
    only then (:attr:`prompt_options`)."""

    mode: str = "off"
    masks: MaskSet | None = None
    reason: str = ""
    id_map: np.ndarray | None = None
    score_min: float | None = None
    scene_fingerprint: str | None = None
    policy: str | None = None
    checkpoint_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"proposal_mask3d must be one of {MODES}, got {self.mode!r}")
        if self.masks is not None and self.checkpoint_id is None:
            self.checkpoint_id = self.masks.checkpoint_id

    @property
    def available(self) -> bool:
        return self.mode != "off" and self.masks is not None

    @property
    def labels_visible(self) -> bool:
        """True when predicted class names may reach the agent (``labels`` condition only)."""
        return self.mode == "labels" and self.masks is not None

    @property
    def prompt_options(self) -> tuple[str, ...]:
        """Prompt template option flags: ``mask3d`` (scale offered), ``mask3d_labels`` (labels condition)."""
        if not self.available:
            return ()
        return ("mask3d", "mask3d_labels") if self.mode == "labels" else ("mask3d",)

    def describe(self) -> dict[str, Any]:
        """``run.json`` config entry (no class names): mode, checkpoint policy and resolved checkpoint, file,
        fingerprints, threshold, counts."""
        d: dict[str, Any] = {"mode": self.mode, "available": self.available}
        if self.mode != "off" and self.policy is not None:
            d["checkpoint_policy"] = self.policy
        if self.masks is not None:
            m = self.masks
            d.update(checkpoint_id=m.checkpoint_id, file=None if m.path is None else m.path.name,
                     geometry_fingerprint=m.geometry_fingerprint, content_sha256=m.digest(), n_masks=m.n_masks,
                     score_min=m.score_min if self.score_min is None else float(self.score_min),
                     id_map=self.id_map is not None)
        elif self.mode != "off":
            if self.checkpoint_id is not None:
                d["checkpoint_id"] = self.checkpoint_id
            d["reason"] = self.reason
        return d


def load_source(scene: Any, mode: str, *, cache_root: str | Path | None = None, checkpoint_id: str | None = None,
                id_map: np.ndarray | None = None, score_min: float | None = None, fingerprint: str | None = None,
                compute: bool = False, ensure_kw: dict[str, Any] | None = None) -> Mask3DSource:
    """A :class:`Mask3DSource` for the plain dataset ``scene`` (a ``LoadedScene`` as loaded, no intervention).

    - ``checkpoint_id``: a policy name (default ``heldout_area``) or an explicit checkpoint id forced for the scene;
      resolved with :func:`pcharness.segment.mask3d.checkpoint_for`.
    - The file is looked up with :func:`pcharness.segment.mask3d.lookup` by the fingerprint of ``scene`` (identity
      transform; ``fingerprint`` skips recomputing it) and read with :func:`pcharness.segment.mask3d.load_masks`
      (validated against the scene's point count, fingerprint and the checkpoint).
    - ``compute=True``: on a cache miss, :func:`pcharness.segment.mask3d.ensure_masks` runs the worker on this plain
      scene (``ensure_kw`` passed through, e.g. a timeout). It is refused for a ``SceneStore``: a run's store may
      hold a rotated scene, and ``~rigid`` runs reuse the plain scene's masks.
    - ``mode == "off"`` loads nothing. No checkpoint for the scene, a missing or bad file, or a failed computation
      gives a source with ``masks=None`` and a ``reason`` (the tool then answers ``PRECONDITION_FAILED`` and the
      prompt does not offer the scale); it never raises for that."""
    if mode not in MODES:
        raise ValueError(f"proposal_mask3d must be one of {MODES}, got {mode!r}")
    if mode == "off":
        return Mask3DSource("off")
    if hasattr(scene, "commit") and hasattr(scene, "scene"):
        raise TypeError("load_source needs the plain dataset scene (a LoadedScene), not a run's SceneStore")
    policy = checkpoint_id or _m3d.DEFAULT_POLICY
    if fingerprint is None:
        fingerprint = _m3d.plain_fingerprint(scene)
    sid = getattr(scene, "scene_id", "?")
    kw = dict(id_map=id_map, score_min=score_min, scene_fingerprint=fingerprint, policy=policy)
    try:
        ckpt = _m3d.checkpoint_for(scene, policy)
    except Mask3DError as e:
        return Mask3DSource(mode, None, f"Mask3D masks for {sid} unavailable: {e}", **kw)
    try:
        p = _m3d.lookup(fingerprint, ckpt, cache_root)
        if p is None and compute:
            p = _m3d.ensure_masks(scene, ckpt, cache=cache_root, **(ensure_kw or {}))
        if p is None:
            return Mask3DSource(mode, None, f"no Mask3D masks cached for {sid} (fingerprint {fingerprint[:12]}, "
                                            f"checkpoint {ckpt})", checkpoint_id=ckpt, **kw)
        masks = _m3d.load_masks(p, n_points=int(len(scene.xyz)), geometry_fingerprint=fingerprint,
                                checkpoint_id=ckpt)
    except Mask3DError as e:
        return Mask3DSource(mode, None, f"Mask3D masks for {sid} unusable: {e}", checkpoint_id=ckpt, **kw)
    return Mask3DSource(mode, masks, "", checkpoint_id=ckpt, **kw)


__all__ = ["ALGORITHM", "FORMAT", "MODES", "Mask3DCandidates", "Mask3DError", "Mask3DSource", "MaskSet", "VERSION",
           "load_source", "mask3d_candidates"]
