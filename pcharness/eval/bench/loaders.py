"""Benchmark loaders: the original public release files -> ground-truth rows. Eval only.

One function per benchmark. Each reads the files of its download (root keys in ``configs/data.yaml``, resolved with
:func:`pcharness.data.roots`; every loader also takes an explicit path for tests) and returns one row per item, in
the release's file order (MSQA: a seeded shuffle of it, see :func:`msqa`).

Ground-truth row (written as ``<out>/<bench>.jsonl`` by ``python -m pcharness.eval.bench.loaders --write-gt OUT``)::

    {"bench", "id", "scene" (ScanNet scan id), "question", "answers": [str], ...}

=============  =====================================  ============================================================
bench          item id                                extra fields
=============  =====================================  ============================================================
scanqa         ``question_id``                        ``object_ids``, ``object_names``
scan2cap       ``<scan>|<obj_id>``                    ``object_id``, ``pred_id``, ``iou``, ``ref_captions``
sqa3d          ``str(question_id)``                   ``situation``, ``pose``, ``answer_type``
msqa           ``msqa_<index>``                       ``situation``, ``pose``, ``judge_question``, ``type``
real3dqa       ``question_id``                        ``situation``, ``pose``, ``question_type``
relspatialqa   ``question_id``                        ``group`` (= id minus its last 2 characters), ``fix``
absspatialqa   ``question_id``                        ``choices`` (A-D), ``answer_letter``
pope           the release's ``id``                   ``label`` (yes/no), ``type``, ``label_suspect``
scanrefer      ``<scan>|<object_id>|<ann_id>``        ``object_ids`` ([int]), ``object_name``
multi3drefer   ``<scan>|<ann_id>``                    ``object_ids`` ([int], may be empty), ``object_name``,
                                                      ``eval_type``
=============  =====================================  ============================================================

``answers`` holds every reference string (Scan2Cap: the reference captions; AbsSpatialQA: the letter; 3D-POPE: the
label; referring benchmarks: empty). ``pose`` is ``{"position": [x, y, z], "rotation": [qx, qy, qz, qw]}`` in the
axis-aligned ScanNet frame, with the observer facing the rotated +x axis:

- SQA3D and Real-3DQA store poses in the raw mesh frame re-centred on the mesh's bounding-box centre, facing the
  body -x axis: ``position = A·(p + c) + t`` with ``c`` the centre of the raw ``_vh_clean_2.ply`` vertices' bounding
  box and ``(A, t)`` the scan's ``axisAlignment``; ``rotation = R(A)·q·Rz(180°)``.
- MSQA positions are already axis-aligned; its quaternions face body -x, so ``rotation = q·Rz(180°)``.

Scan2Cap items are the ScanRefer validation objects matched to Mask3D proposals in the 3D-LLaVA evaluation data
(``scan2cap_mask3d_val.json``); ``pred_id`` indexes ``mask3d_inst_seg/<scan>.pt`` and is the object shown to the
agent. :func:`scan2cap_corpus` gives the captioning corpus (``scan2cap_val_corpus.json``).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from pcharness.data import roots

#: The ten benchmarks, in report order.
BENCHES: tuple[str, ...] = ("scanqa", "scan2cap", "sqa3d", "msqa", "real3dqa", "relspatialqa", "absspatialqa",
                            "pope", "scanrefer", "multi3drefer")
#: Referring benchmarks (predictions are point sets).
REFER: tuple[str, ...] = ("scanrefer", "multi3drefer")
#: Benchmarks with an observer situation and pose.
SITUATED: tuple[str, ...] = ("sqa3d", "msqa", "real3dqa")
#: Task type of each benchmark: ``qa`` (open answer), ``caption``, ``yesno``, ``mc`` (letter), ``refer``.
TASK_TYPE: dict[str, str] = {"scanqa": "qa", "scan2cap": "caption", "sqa3d": "qa", "msqa": "qa", "real3dqa": "qa",
                             "relspatialqa": "qa", "absspatialqa": "mc", "pope": "yesno", "scanrefer": "refer",
                             "multi3drefer": "refer"}
#: ``configs/data.yaml`` root key of each benchmark's download.
DATA_KEY: dict[str, str] = {"scanqa": "scanqa", "scan2cap": "scan2cap_mask3d", "sqa3d": "sqa3d_original",
                            "msqa": "msqa", "real3dqa": "real3dqa", "relspatialqa": "scanreqa",
                            "absspatialqa": "scanreqa", "pope": "pope3d", "scanrefer": "scanrefer",
                            "multi3drefer": "multi3drefer"}
SCANS_KEY = "scannet_scans"
#: Seed of the MSQA item order.
MSQA_SEED = 20261010
SCAN2CAP_QUESTION = "Describe this object."
POPE_KINDS = ("random", "popular", "adversarial")
POPE_ZIP = "scannet_scannet200.zip"


# ------------------------------------------------------------------------------------------------ helpers
def data_path(key: str, profile: str | None = None) -> Path:
    """The configured root of ``key`` (KeyError if unconfigured)."""
    return roots(profile)[key]


def _root(path: str | os.PathLike | None, key: str, profile: str | None) -> Path:
    return Path(path) if path is not None else data_path(key, profile)


def _json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def check_bench(bench: str) -> str:
    if bench not in BENCHES:
        raise ValueError(f"unknown benchmark {bench!r}; expected one of {BENCHES}")
    return bench


def parse_benches(spec: str | Iterable[str] | None) -> list[str]:
    """``None``/``"all"`` -> every benchmark; else a comma list or iterable, validated, in :data:`BENCHES` order."""
    if spec is None or spec == "all":
        return list(BENCHES)
    names = [s.strip() for s in (spec.split(",") if isinstance(spec, str) else spec) if s.strip()]
    bad = [n for n in names if n not in BENCHES]
    if bad:
        raise ValueError(f"unknown benchmarks {bad}; expected {BENCHES}")
    return [b for b in BENCHES if b in names]


# ------------------------------------------------------------------------------------------------ poses
@lru_cache(maxsize=512)
def _scan_frame(scans_root: str, scan: str) -> tuple[np.ndarray, np.ndarray]:
    """``(axisAlignment 4x4, bounding-box centre of the raw vertices)`` of a scan."""
    from pcharness.data.scannet import read_axis_alignment, read_ply_vertices

    d = Path(scans_root) / scan
    v = read_ply_vertices(d / f"{scan}_vh_clean_2.ply")
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    m = read_axis_alignment(d / f"{scan}.txt")
    if m is None:
        raise ValueError(f"{scan}: no axisAlignment in {d / f'{scan}.txt'}")
    return m, ((xyz.max(0) + xyz.min(0)) / np.float32(2.0)).astype(np.float64)  # in the vertices' float32


def _half_turn():
    from scipy.spatial.transform import Rotation

    return Rotation.from_euler("z", 180, degrees=True)


def centred_pose_to_aligned(position: dict[str, float], rotation: dict[str, float], axis_alignment: np.ndarray,
                            centre: np.ndarray) -> dict[str, list[float]]:
    """SQA3D / Real-3DQA pose (``{"x","y","z"}``, ``{"_x","_y","_z","_w"}``; raw frame re-centred on the bounding-box
    centre, facing body -x) -> axis-aligned pose facing +x (module docstring)."""
    from scipy.spatial.transform import Rotation

    m = np.asarray(axis_alignment, dtype=np.float64).reshape(4, 4)
    p = m[:3, :3] @ (np.array([position["x"], position["y"], position["z"]], dtype=np.float64) + centre) + m[:3, 3]
    q = (Rotation.from_matrix(m[:3, :3]) * Rotation.from_quat([rotation["_x"], rotation["_y"], rotation["_z"],
                                                                 rotation["_w"]]) * _half_turn())
    return {"position": [float(v) for v in p], "rotation": [float(v) for v in q.as_quat()]}


def msqa_pose(position: list[float], rotation: list[float]) -> dict[str, list[float]]:
    """MSQA pose (axis-aligned position, quaternion facing body -x) -> pose facing +x."""
    from scipy.spatial.transform import Rotation

    q = Rotation.from_quat(rotation) * _half_turn()
    return {"position": [float(v) for v in position], "rotation": [float(v) for v in q.as_quat()]}


# ------------------------------------------------------------------------------------------------ loaders
def scanqa(path: str | os.PathLike | None = None, profile: str | None = None) -> list[dict[str, Any]]:
    """ScanQA validation set (``ScanQA_v1.0_val.json``, 4675 items)."""
    rows = _json(_root(path, "scanqa", profile) / "ScanQA_v1.0_val.json")
    return [{"bench": "scanqa", "id": str(r["question_id"]), "scene": r["scene_id"], "question": r["question"],
             "answers": list(r["answers"]), "object_ids": [int(x) for x in r.get("object_ids") or []],
             "object_names": list(r.get("object_names") or [])} for r in rows]


def _situated(bench: str, items: list[dict[str, Any]], scans: str | os.PathLike | None,
              profile: str | None) -> list[dict[str, Any]]:
    root = str(_root(scans, SCANS_KEY, profile))
    for it in items:
        m, c = _scan_frame(root, it["scene"])
        it["pose"] = centred_pose_to_aligned(it.pop("_position"), it.pop("_rotation"), m, c)
    return items


def sqa3d(path: str | os.PathLike | None = None, profile: str | None = None, *,
          scans: str | os.PathLike | None = None) -> list[dict[str, Any]]:
    """SQA3D test set (``v1_balanced_{questions,sqa_annotations}_test_scannetv2.json``, 3519 items). Needs the
    ScanNet scans for the pose conversion."""
    root = _root(path, "sqa3d_original", profile)
    qs = _json(root / "v1_balanced_questions_test_scannetv2.json")["questions"]
    ann = {r["question_id"]: r for r in _json(root / "v1_balanced_sqa_annotations_test_scannetv2.json")["annotations"]}
    items = []
    for q in qs:
        a = ann[q["question_id"]]
        items.append({"bench": "sqa3d", "id": str(q["question_id"]), "scene": q["scene_id"],
                      "question": q["question"], "answers": [x["answer"] for x in a["answers"]],
                      "situation": q["situation"], "answer_type": a.get("answer_type"),
                      "_position": a["position"], "_rotation": a["rotation"]})
    return _situated("sqa3d", items, scans, profile)


def real3dqa(path: str | os.PathLike | None = None, profile: str | None = None, *,
             scans: str | os.PathLike | None = None) -> list[dict[str, Any]]:
    """Real-3DQA debiased test set (``data/test/debiased_test.jsonl``, 1485 items). Needs the ScanNet scans."""
    root = _root(path, "real3dqa", profile)
    f = root / "data" / "test" / "debiased_test.jsonl"
    rows = _jsonl(f if f.is_file() else root / "debiased_test.jsonl")
    items = [{"bench": "real3dqa", "id": str(r["question_id"]), "scene": r["scene_id"], "question": r["question"],
              "answers": [r["answer"]], "situation": r["situation"], "question_type": r.get("question_type"),
              "_position": r["position"], "_rotation": r["rotation"]} for r in rows]
    return _situated("real3dqa", items, scans, profile)


def msqa(path: str | os.PathLike | None = None, profile: str | None = None,
         seed: int = MSQA_SEED) -> list[dict[str, Any]]:
    """MSQA test set, pure-text release (``situated_qa_test_pure_txt.json``, 826 items), ids ``msqa_<index>``, in
    the order of ``random.Random(seed).shuffle`` applied to the file order."""
    rows = list(_json(_root(path, "msqa", profile) / "situated_qa_test_pure_txt.json"))
    random.Random(seed).shuffle(rows)
    out = [{"bench": "msqa", "id": f"msqa_{r['index']}", "scene": r["scene_id"], "question": r["question"],
            "answers": list(r["answers"]), "situation": r["situation"],
            "pose": msqa_pose(r["position"], r["rotation"]),
            "judge_question": f"{r['situation']} {r['question']}", "type": r.get("type")} for r in rows]
    if len({r["id"] for r in out}) != len(out):
        raise ValueError("MSQA: duplicate index values")
    return out


def relspatialqa(path: str | os.PathLike | None = None, profile: str | None = None, *,
                 fix: str | os.PathLike | None = None, check_sha256: bool = True) -> list[dict[str, Any]]:
    """ScanReQA RelSpatialQA (``Rel_SpatialQA.json``, 5523 items) with the shipped fix applied (11 items corrected,
    one group of 2 dropped: 5521 items). ``group`` = the id without its last two characters."""
    from pcharness.eval.bench.fixes import apply_relspatialqa_fix

    f = _root(path, "scanreqa", profile) / "Rel_SpatialQA.json"
    rows = apply_relspatialqa_fix(_json(f), upstream=f, fix=fix, check_sha256=check_sha256)
    return [{"bench": "relspatialqa", "id": str(r["question_id"]), "scene": r["scene_id"],
             "question": r["question"], "answers": list(r["answers"]), "group": str(r["question_id"])[:-2],
             **({"fix": r["fix"]} if "fix" in r else {})} for r in rows]


def absspatialqa(path: str | os.PathLike | None = None, profile: str | None = None) -> list[dict[str, Any]]:
    """ScanReQA AbsSpatialQA (``Abs_SpatialQA.json``, 2673 items; four coordinate options A-D in the question)."""
    rows = _json(_root(path, "scanreqa", profile) / "Abs_SpatialQA.json")
    return [{"bench": "absspatialqa", "id": str(r["question_id"]), "scene": r["scene_id"],
             "question": r["question"], "answers": [r["answers"][0]], "choices": ["A", "B", "C", "D"],
             "answer_letter": r["answers"][0]} for r in rows]


def _pope_files(path: Path) -> dict[str, list[dict[str, Any]]]:
    names = {k: f"{k}_template_1.json" for k in POPE_KINDS}
    if path.is_dir() and all((path / n).is_file() for n in names.values()):
        return {k: _json(path / n) for k, n in names.items()}
    z = path / POPE_ZIP if path.is_dir() else path
    with zipfile.ZipFile(z) as zf:
        return {k: json.loads(zf.read(n)) for k, n in names.items()}


def pope(path: str | os.PathLike | None = None, profile: str | None = None, *,
         suspects: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """3D-POPE on ScanNet200, template 1 (``{random,popular,adversarial}_template_1.json`` of
    ``scannet_scannet200.zip``, 5142 items). ``label_suspect`` marks the shipped list of "no" items whose category is
    annotated in the scan (:mod:`pcharness.eval.bench.fixes`); ``suspects`` overrides that list."""
    from pcharness.eval.bench.fixes import pope_suspect_ids

    flagged = set(pope_suspect_ids() if suspects is None else suspects)
    out = []
    for kind, rows in _pope_files(_root(path, "pope3d", profile)).items():
        for r in rows:
            label = str(r["ground_truth_answer"]).strip().lower()
            out.append({"bench": "pope", "id": str(r["id"]), "scene": r["scene_id"],
                        "question": r["conversations"][0]["value"].replace("<image>", "").strip(),
                        "answers": [label], "label": label, "type": kind, "label_suspect": str(r["id"]) in flagged})
    return out


def scanrefer(path: str | os.PathLike | None = None, profile: str | None = None) -> list[dict[str, Any]]:
    """ScanRefer validation set (``ScanRefer_filtered_val.json``, 9508 descriptions)."""
    rows = _json(_root(path, "scanrefer", profile) / "ScanRefer_filtered_val.json")
    return [{"bench": "scanrefer", "id": f"{r['scene_id']}|{r['object_id']}|{r['ann_id']}", "scene": r["scene_id"],
             "question": r["description"], "answers": [], "object_ids": [int(r["object_id"])],
             "object_name": r.get("object_name")} for r in rows]


def multi3drefer(path: str | os.PathLike | None = None, profile: str | None = None) -> list[dict[str, Any]]:
    """Multi3DRefer validation set (``multi3drefer_val.json``, 11120 descriptions, zero-target ones included)."""
    rows = _json(_root(path, "multi3drefer", profile) / "multi3drefer_val.json")
    return [{"bench": "multi3drefer", "id": f"{r['scene_id']}|{r['ann_id']}", "scene": r["scene_id"],
             "question": r["description"], "answers": [], "object_ids": [int(x) for x in r["object_ids"]],
             "object_name": r.get("object_name"), "eval_type": r.get("eval_type")} for r in rows]


def scan2cap(path: str | os.PathLike | None = None, profile: str | None = None) -> list[dict[str, Any]]:
    """Scan2Cap validation objects with their matched Mask3D proposal (``scan2cap_mask3d_val.json``, 2007 items).
    ``pred_id`` is the proposal index in ``mask3d_inst_seg/<scan>.pt`` (the object the agent describes), ``iou`` the
    release's IoU between the proposal box and the object's box."""
    rows = _json(_root(path, "scan2cap_mask3d", profile) / "scan2cap_mask3d_val.json")
    return [{"bench": "scan2cap", "id": f"{r['scene_id']}|{r['obj_id']}", "scene": r["scene_id"],
             "question": SCAN2CAP_QUESTION, "answers": list(r["ref_captions"]), "object_id": int(r["obj_id"]),
             "pred_id": int(r["pred_id"]), "iou": float(r["iou"]), "ref_captions": list(r["ref_captions"])}
            for r in rows]


def scan2cap_corpus(path: str | os.PathLike | None = None, profile: str | None = None) -> dict[str, list[str]]:
    """The Scan2Cap captioning corpus ``{"<scan>|<object id>": [captions]}`` (``scan2cap_val_corpus.json``)."""
    return {str(k): list(v) for k, v in _json(_root(path, "scan2cap_mask3d", profile) /
                                             "scan2cap_val_corpus.json").items()}


def proposals_path(scan: str, path: str | os.PathLike | None = None, profile: str | None = None) -> Path:
    """``<scan2cap_mask3d>/mask3d_inst_seg/<scan>.pt``: the Mask3D proposals Scan2Cap's ``pred_id`` indexes."""
    return _root(path, "scan2cap_mask3d", profile) / "mask3d_inst_seg" / f"{scan}.pt"


LOADERS: dict[str, Callable[..., list[dict[str, Any]]]] = {
    "scanqa": scanqa, "scan2cap": scan2cap, "sqa3d": sqa3d, "msqa": msqa, "real3dqa": real3dqa,
    "relspatialqa": relspatialqa, "absspatialqa": absspatialqa, "pope": pope, "scanrefer": scanrefer,
    "multi3drefer": multi3drefer}


def load(bench: str, profile: str | None = None) -> list[dict[str, Any]]:
    """The ground-truth rows of ``bench`` from the configured download."""
    rows = LOADERS[check_bench(bench)](profile=profile)
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{bench}: duplicate item ids")
    return rows


@lru_cache(maxsize=16)
def _cached(bench: str, profile: str | None) -> tuple[dict[str, Any], ...]:
    return tuple(load(bench, profile))


def gt_rows(bench: str, profile: str | None = None) -> list[dict[str, Any]]:
    """:func:`load`, cached per process (do not mutate the rows)."""
    return list(_cached(check_bench(bench), profile))


def available(bench: str, profile: str | None = None) -> bool:
    """Whether the download of ``bench`` is configured and present (tests skip otherwise)."""
    try:
        p = data_path(DATA_KEY[check_bench(bench)], profile)
    except (KeyError, ValueError):
        return False
    return p.exists()


def write_jsonl(path: str | os.PathLike, rows: Iterable[dict[str, Any]]) -> Path:
    """Write rows as JSONL atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return path


def write_gt(out: str | os.PathLike, benches: str | Iterable[str] | None = None,
             profile: str | None = None) -> dict[str, int]:
    """Write ``<out>/<bench>.jsonl`` for ``benches`` (and ``<out>/scan2cap_corpus.jsonl`` with Scan2Cap).
    Returns ``{bench: n_rows}``."""
    out = Path(out)
    counts = {}
    for b in parse_benches(benches):
        rows = load(b, profile)
        write_jsonl(out / f"{b}.jsonl", rows)
        counts[b] = len(rows)
        if b == "scan2cap":
            write_jsonl(out / "scan2cap_corpus.jsonl",
                        ({"key": k, "captions": v} for k, v in scan2cap_corpus(profile=profile).items()))
    return counts


def read_gt(gt_dir: str | os.PathLike, bench: str) -> list[dict[str, Any]]:
    """The rows of ``<gt_dir>/<bench>.jsonl``."""
    return _jsonl(Path(gt_dir) / f"{check_bench(bench)}.jsonl")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pcharness.eval.bench.loaders",
                                 description="Read the original benchmark files and write ground-truth rows.")
    ap.add_argument("--write-gt", metavar="OUT", help="write <OUT>/<bench>.jsonl")
    ap.add_argument("--bench", default="all", help="comma list or 'all' (default)")
    ap.add_argument("--profile", default=None, help="data profile (default: configs/data.yaml)")
    a = ap.parse_args(argv)
    if a.write_gt:
        counts = write_gt(a.write_gt, a.bench, a.profile)
    else:
        counts = {b: len(load(b, a.profile)) for b in parse_benches(a.bench)}
    for b, n in counts.items():
        print(f"{b:13s} {n:6d}")
    print(f"{'total':13s} {sum(counts.values()):6d}")
    if a.write_gt:
        print(f"wrote {a.write_gt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
