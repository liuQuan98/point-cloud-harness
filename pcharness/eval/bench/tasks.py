"""Benchmark items as agent-safe harness tasks: one :class:`BenchTask` per ground-truth row. Eval only.

Task text
---------
Each benchmark item is rendered into one of six fixed templates (:data:`TEMPLATES`) with ``template.format(...)``
and trailing newlines stripped:

==============  ==============================  ====================================================================
template        benchmarks                      notes
==============  ==============================  ====================================================================
``open_qa``     ScanQA, RelSpatialQA
``situated_qa`` SQA3D, MSQA, Real-3DQA          ``Situation: ...`` plus the line pointing to ``view.ego``
``yesno``       3D-POPE
``mc_coord``    AbsSpatialQA                    the four coordinate options are part of the question
``caption``     Scan2Cap                        preceded by :data:`ICL_HEADER` and the five :data:`ICL_EXAMPLES`
``refer``       ScanRefer, Multi3DRefer         only the grounding is scored
==============  ==============================  ====================================================================

The ICL examples are five ScanRefer *training* descriptions (other scenes), shown for the expected caption style.

Frame and pose
--------------
``world`` is the axis-aligned ScanNet frame (the ``scannet_neutral`` adapter applies ``axisAlignment``), the frame
of every question coordinate and pose. A situated pose ``{"position", "rotation"}`` (observer facing the rotated
+x axis) becomes the protocol ego frame ``{"position": [x, y, z], "yaw_deg": θ}``, ``θ = atan2(f_y, f_x)`` of the
rotated +x axis. Its z carries no information; ``view.ego`` sets the eye height itself. The numbers are not in the
task text.

Agent-visible data
------------------
Scene references are neutral (``{"adapter": "scannet_neutral", "scene_id": "scene-<10 hex>"}``), task ids are
``bench-<answer_kind>-<12 hex>`` (a hash of the benchmark and item id), and :func:`payload_problems` checks every
task: exact re-render, no ScanNet scan names or item ids anywhere, no benchmark names or annotation words outside
the question, and no reference answer in the text beyond what the template itself contains.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from pcharness.eval.bench.loaders import BENCHES, TASK_TYPE, gt_rows, parse_benches
from pcharness.eval.bench.scenes import ADAPTER, scene_ref

EGO_LINE = "The observer's pose (position and facing direction) is available through view.ego."
_ANSWER_RULES = ("Answer the question about the scene.\nUse a short noun phrase or spatial phrase, usually 1–5 "
                 "words.\nUse an Arabic numeral for a count.\nDo not repeat the question.\nProvide your single best "
                 "answer, without alternatives or explanation.\nDo not replace object names with view IDs or object "
                 "IDs.\n\n")
#: The task templates (see the module docstring).
TEMPLATES: dict[str, str] = {
    "open_qa": _ANSWER_RULES + "Question: {question}\nAnswer:\n",
    "situated_qa": _ANSWER_RULES + "Situation: {situation}\n" + EGO_LINE + "\nQuestion: {question}\nAnswer:\n",
    "yesno": ("Determine whether the object category asked about is present\nin the scanned scene represented by the "
              "point cloud.\nDo not infer presence merely because an object would normally\noccur in this type of "
              "room.\nReturn exactly one word: Yes or No.\n\nQuestion: {question}\nAnswer:\n"),
    "mc_coord": ("Coordinates are in metres in the scene frame (world): z points up; x and y are horizontal.\n"
                 "Question: {question}\nAnswer with exactly one letter: A, B, C or D.\n"),
    "caption": ("Describe the given object (outlined in cyan in the views) in one sentence, as in a dense-captioning "
                "dataset: its appearance and its position relative to nearby objects.\nAnswer:\n"),
    "refer": ('Find every object that the description refers to: it may be zero, one or several objects.\n'
              'Ground every point of the described object (all of them if several) in answer.final with role '
              '"target"; ground nothing if no object matches.\n'
              "Give a short answer text (e.g. the object's name); only the grounding is scored.\n\n"
              'Description: {question}\nAnswer:\n'),
}
#: sha256 of each template (a test pins them: published episodes used exactly these texts).
TEMPLATE_SHA256: dict[str, str] = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in TEMPLATES.items()}
ICL_HEADER = ("Example descriptions of other objects, written by annotators of this dataset for other scenes (they show "
              "the expected style only):")
ICL_EXAMPLES: tuple[str, ...] = (
    "this is a light brown nightstand, with a lamp on top that is comprised of three rings mounted on a black stand.  "
    "this nightstand sits against a wall, between two beds that each have white sheets and a brown cover.",
    "it is a white desk. the white desk is sitting in front of the wall.",
    "the chair is pulled slightly away from the table. there is another chair to the right of the chair. there is a "
    "tablet, keyboard and a container on the table where the chair is.",
    "there is a black door. placed between another two doors.",
    "this small plastic trash bin is actually a bucket. it is under the desk near the printer.",
)
#: Benchmarks whose caption tasks get the ICL examples.
ICL_BENCHES = ("scan2cap",)

TEMPLATE_IDS = tuple(TEMPLATES)
#: Answer format kinds: how ``answer.final`` becomes the prediction (:mod:`pcharness.eval.bench.answer`).
ANSWER_KINDS = ("open_qa", "yesno", "mc", "caption", "refer")
#: Per-question request cap.
MAX_REQUESTS = 10
#: Image budget written into the closed ``AgentTask`` form when none is given.
DEFAULT_MAX_IMAGES = 12
#: Fields of a task the agent side may see (``BenchTask.agent_view()``); ``bench`` and ``item_id`` are runner-side.
AGENT_KEYS = ("task_id", "scene_ref", "prompt", "answer_kind", "template_id", "given_object", "ego_pose", "choices",
              "max_requests")
KEY_KEYS = ("bench", "item_id")
#: Display-only fields (optional in a record): ``question``, the dataset's own question text (with the situation),
#: shown to people (GUI, review pages) instead of the full prompt. It is part of the prompt already.
DISPLAY_KEYS = ("question",)
TASK_ID_RE = re.compile(r"^bench-(open_qa|yesno|mc|caption|refer)-[0-9a-f]{12}$")
SCENE_ID_RE = re.compile(r"^scene-[0-9a-f]{10}$")
_TASK_SALT = "pch-bench-task-v1"


@dataclass(frozen=True)
class BenchTask:
    """One benchmark item as a harness task.

    Agent-visible (:data:`AGENT_KEYS`):

    - ``task_id``: ``bench-<answer_kind>-<sha256(salt|bench|item_id)[:12]>``; neutral, unique.
    - ``scene_ref``: ``{"adapter": "scannet_neutral", "scene_id": "scene-<10 hex>", "load_opts": {}}`` for
      :func:`pcharness.data.load_scene` (neutral id; no paths).
    - ``prompt``: the task text (:data:`TEMPLATES`).
    - ``answer_kind``: ``open_qa`` | ``yesno`` | ``mc`` | ``caption`` | ``refer``: how ``answer.final`` becomes the
      prediction (captions also collapse whitespace; ``refer``: the target groundings' point ids).
    - ``template_id``: one of :data:`TEMPLATE_IDS` (``situated_qa`` marks a situated question).
    - ``given_object``: captions only: ``{"proposal_id": k}``, the index of the object's Mask3D proposal in the
      Scan2Cap proposal file of the scene (point ids = PLY vertex rows); the object to describe. None otherwise.
    - ``ego_pose``: situated questions only: ``{"position": [x, y, z], "yaw_deg": θ}`` in ``world``, the protocol
      ego-frame form (forward = (cos θ, sin θ, 0)); z carries no information. None otherwise.
    - ``choices``: AbsSpatialQA only: ``["A", "B", "C", "D"]`` (the options themselves are in the question text).
    - ``max_requests``: the episode's request cap, 10.

    Runner-side, **never shown to the agent**: ``bench`` and ``item_id`` (the original id; predictions are written as
    ``preds/<bench>.jsonl`` rows ``{"id": item_id, "answer": ...}`` or ``{"id", "point_indices", ...}``).
    """

    task_id: str
    scene_ref: dict[str, Any]
    prompt: str
    answer_kind: str
    template_id: str
    bench: str
    item_id: str
    given_object: dict[str, int] | None = None
    ego_pose: dict[str, Any] | None = None
    choices: tuple[str, ...] | None = None
    max_requests: int = MAX_REQUESTS
    question: str = ""

    def __post_init__(self) -> None:
        if not TASK_ID_RE.match(self.task_id or ""):
            raise ValueError(f"bad benchmark task_id {self.task_id!r}")
        if self.answer_kind not in ANSWER_KINDS or self.template_id not in TEMPLATE_IDS:
            raise ValueError(f"bad answer_kind/template_id {self.answer_kind!r}/{self.template_id!r}")
        if self.bench not in BENCHES:
            raise ValueError(f"unknown benchmark {self.bench!r}")
        if set(self.scene_ref) != {"adapter", "scene_id", "load_opts"}:
            raise ValueError(f"bad scene_ref {self.scene_ref!r}")
        if self.choices is not None:
            object.__setattr__(self, "choices", tuple(self.choices))

    def to_dict(self) -> dict[str, Any]:
        """Every field (agent-visible and runner-side), JSON-serialisable."""
        return {**self.agent_view(), "bench": self.bench, "item_id": self.item_id, "question": self.question}

    def agent_view(self) -> dict[str, Any]:
        """Only the agent-visible fields (:data:`AGENT_KEYS`)."""
        return json.loads(json.dumps({
            "task_id": self.task_id, "scene_ref": self.scene_ref, "prompt": self.prompt,
            "answer_kind": self.answer_kind, "template_id": self.template_id, "given_object": self.given_object,
            "ego_pose": self.ego_pose, "choices": list(self.choices) if self.choices is not None else None,
            "max_requests": self.max_requests}))

    def as_agent_task_dict(self, track: str = "T1", max_images: int | None = None) -> dict[str, Any]:
        """The closed ``AgentTask`` form (``task_id, scene_ref, prompt, track, edit, initial_views, budget``),
        accepted by :func:`pcharness.agent.backends.task_from_dict`. The benchmark extras (given object, ego pose,
        answer kind) are not in it; the engine takes them from the record."""
        from pcharness.agent.loop import DEFAULT_INITIAL_VIEWS

        imgs = DEFAULT_MAX_IMAGES if max_images is None else int(max_images)
        return json.loads(json.dumps({
            "task_id": self.task_id, "scene_ref": self.scene_ref, "prompt": self.prompt, "track": track,
            "edit": False, "initial_views": list(DEFAULT_INITIAL_VIEWS),
            "budget": {"max_requests": self.max_requests, "max_images": imgs}}))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BenchTask":
        """Inverse of :meth:`to_dict` (closed key set)."""
        if not set(AGENT_KEYS) | set(KEY_KEYS) <= set(d) <= set(AGENT_KEYS) | set(KEY_KEYS) | set(DISPLAY_KEYS):
            raise ValueError(f"BenchTask keys must be {AGENT_KEYS + KEY_KEYS} (+ optional {DISPLAY_KEYS}), got "
                             f"{sorted(d)}")
        return cls(d["task_id"], dict(d["scene_ref"]), d["prompt"], d["answer_kind"], d["template_id"], d["bench"],
                   d["item_id"], d["given_object"], d["ego_pose"], d["choices"], int(d["max_requests"]),
                   str(d.get("question") or ""))


# -- rendering --------------------------------------------------------------------------------------------------------
def template_text(template_id: str, *, ego: bool = True) -> str:
    """The template ``template_id``; ``ego=False`` leaves out the ``view.ego`` line (a situated item without a pose)."""
    t = TEMPLATES[template_id]
    return t.replace(EGO_LINE + "\n", "") if (template_id == "situated_qa" and not ego) else t


def template_for(row: dict[str, Any]) -> str:
    """Template id of a ground-truth row."""
    task = TASK_TYPE[row["bench"]]
    if task == "qa":
        return "situated_qa" if row.get("situation") else "open_qa"
    return {"caption": "caption", "yesno": "yesno", "mc": "mc_coord", "refer": "refer"}[task]


def answer_kind_for(template_id: str) -> str:
    return {"yesno": "yesno", "mc_coord": "mc", "caption": "caption", "refer": "refer"}.get(template_id, "open_qa")


def _icl_block() -> str:
    return ICL_HEADER + "\n" + "\n".join(f"- {e}" for e in ICL_EXAMPLES) + "\n\n"


def render_text(row: dict[str, Any]) -> tuple[str, str]:
    """``(template_id, task text)`` for one ground-truth row."""
    tid = template_for(row)
    t = template_text(tid, ego=row.get("pose") is not None)
    fields = {"question": row["question"]}
    if tid == "situated_qa":
        fields["situation"] = row["situation"]
    if tid == "mc_coord":
        fields["question"] = row["question"].rstrip("\n")
    text = t.format(**fields).rstrip("\n")
    if tid == "caption" and row["bench"] in ICL_BENCHES:
        text = _icl_block() + text
    return tid, text


@lru_cache(maxsize=64)
def template_constants(tid: str, bench: str) -> str:
    """The fixed text a task of this kind contains (for the answer-leak count)."""
    return (_icl_block() if tid == "caption" and bench in ICL_BENCHES else "") + TEMPLATES[tid]


def ego_pose_from(pose: dict[str, Any]) -> dict[str, Any]:
    """Pose ``{"position": [x,y,z], "rotation": [qx,qy,qz,qw]}`` (axis-aligned; faces the rotated +x) -> protocol ego
    frame ``{"position": [x,y,z], "yaw_deg": θ}`` (rounded to 1e-4)."""
    x, y, z, w = (float(v) for v in pose["rotation"])
    nq = math.sqrt(x * x + y * y + z * z + w * w)
    if nq < 1e-12:
        raise ValueError("zero quaternion")
    x, y, z, w = x / nq, y / nq, z / nq, w / nq
    fx, fy = 1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z)  # first column of R(q)
    if math.hypot(fx, fy) < 1e-9:
        raise ValueError("pose forward axis is vertical")
    yaw = round(math.degrees(math.atan2(fy, fx)), 4)
    return {"position": [round(float(v), 4) for v in pose["position"]], "yaw_deg": 0.0 if yaw == 0 else yaw}


def make_task_id(bench: str, item_id: str, answer_kind: str) -> str:
    h = hashlib.sha256(f"{_TASK_SALT}|{bench}|{item_id}".encode()).hexdigest()[:12]
    return f"bench-{answer_kind}-{h}"


def display_question(row: dict[str, Any]) -> str:
    """The dataset's own question for people: ``Situation: ...`` (situated items) and the question text
    (AbsSpatialQA's options are part of it)."""
    q = str(row.get("question") or "").strip()
    return f"Situation: {str(row['situation']).strip()}\n{q}" if row.get("situation") else q


def task_from_row(row: dict[str, Any]) -> BenchTask:
    """Build the task for one ground-truth row (only its agent-safe fields are used)."""
    tid, text = render_text(row)
    kind = answer_kind_for(tid)
    bench, item = str(row["bench"]), str(row["id"])
    if tid == "caption" and row.get("pred_id") is None:
        raise ValueError(f"caption item without pred_id: {bench}/{item}")
    given = {"proposal_id": int(row["pred_id"])} if tid == "caption" else None
    ego = ego_pose_from(row["pose"]) if (tid == "situated_qa" and row.get("pose") is not None) else None
    choices = tuple(row["choices"]) if tid == "mc_coord" else None
    return BenchTask(make_task_id(bench, item, kind), scene_ref(row["scene"]), text, kind, tid, bench, item, given,
                     ego, choices, question=display_question(row))


def build_tasks(benches: str | Iterable[str] | None = None, profile: str | None = None) -> list[BenchTask]:
    """Tasks for every item of ``benches`` (default all), in benchmark then file order."""
    out = [task_from_row(r) for b in parse_benches(benches) for r in gt_rows(b, profile)]
    dup = [k for k, n in Counter(t.task_id for t in out).items() if n > 1]
    if dup:
        raise ValueError(f"duplicate benchmark task ids: {dup[:5]}")
    return out


def write_tasks(tasks: Iterable[BenchTask], path: str | os.PathLike) -> Path:
    """Write full records (agent fields plus ``bench``/``item_id``) as JSONL, atomically. Eval-side file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)
    return path


def read_tasks(path: str | os.PathLike) -> list[BenchTask]:
    """Inverse of :func:`write_tasks`."""
    with open(path, encoding="utf-8") as f:
        return [BenchTask.from_dict(json.loads(line)) for line in f if line.strip()]


# -- payload check ----------------------------------------------------------------------------------------------------
#: Never outside the benchmark's own question/situation text (unless the fixed template has it).
FORBIDDEN_OUTSIDE_QUESTION = ("ground truth", "object id", "instance id", "annotation", *BENCHES)
_SCAN_RE = re.compile(r"scene[0-9]{4}_[0-9]{2}")


def _strings(obj: Any) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for k, v in obj.items() for s in [str(k), *_strings(v)]]
    if isinstance(obj, (list, tuple)):
        return [s for v in obj for s in _strings(v)]
    return []


def reference_strings(row: dict[str, Any]) -> list[str]:
    """The reference answer strings of a ground-truth row (for the leak check)."""
    return [s for s in row.get("answers") or [] if isinstance(s, str)]


def payload_problems(task: BenchTask, row: dict[str, Any], answers: list[str] | None = None) -> list[str]:
    """Problems with one task's agent-visible payload (empty list = clean). ``row`` is the task's ground-truth row;
    ``answers`` its reference strings (default: :func:`reference_strings` of ``row``)."""
    p: list[str] = []
    view = task.agent_view()
    if set(view) != set(AGENT_KEYS):
        p.append(f"agent keys {sorted(view)}")
    ref = view["scene_ref"]
    if ref.get("adapter") != ADAPTER or not SCENE_ID_RE.match(str(ref.get("scene_id"))) or ref.get("load_opts") != {}:
        p.append(f"scene_ref not neutral: {ref}")
    if not TASK_ID_RE.match(view["task_id"]):
        p.append("task_id form")
    tid, text = render_text(row)
    if view["prompt"] != text or view["template_id"] != tid:
        p.append("prompt differs from the template rendering")
    if view["given_object"] is not None and (set(view["given_object"]) != {"proposal_id"}
                                             or not isinstance(view["given_object"]["proposal_id"], int)):
        p.append(f"given_object {view['given_object']}")
    if view["ego_pose"] is not None:
        e = view["ego_pose"]
        if set(e) != {"position", "yaw_deg"} or len(e["position"]) != 3 or not all(
                isinstance(v, (int, float)) for v in [*e["position"], e["yaw_deg"]]):
            p.append(f"ego_pose {e}")
    full = "\n".join(_strings(view))
    low = full.lower()
    if _SCAN_RE.search(low):
        p.append("ScanNet scan name in the payload")
    if len(task.item_id) >= 6 and task.item_id.lower() in low:
        p.append("item id in the payload")
    resid = full
    for s in (row.get("situation"), row.get("question")):
        if s:
            resid = resid.replace(s.rstrip("\n"), " ")
    rlow = resid.lower()
    consts = template_constants(tid, task.bench).lower()
    for tok in FORBIDDEN_OUTSIDE_QUESTION:
        pat = rf"\b{re.escape(tok)}\b"
        if re.search(pat, rlow) and not re.search(pat, consts):
            p.append(f"forbidden token {tok!r} outside the question")
    text_resid = view["prompt"]
    for s in (row.get("situation"), row.get("question")):
        if s:
            text_resid = text_resid.replace(s.rstrip("\n"), " ")
    tlow = text_resid.lower()
    for ans in (reference_strings(row) if answers is None else answers):
        a = ans.strip().lower().rstrip(".")
        if not a:
            continue
        pat = rf"(?<![a-z0-9]){re.escape(a)}(?![a-z0-9])"
        if len(re.findall(pat, tlow)) > len(re.findall(pat, consts)):
            p.append(f"reference answer {a[:40]!r} in the payload text")
    return p


def check_all(benches: str | Iterable[str] | None = None, profile: str | None = None
              ) -> tuple[dict[str, int], list[tuple[str, str, list[str]]]]:
    """Build and check every task of ``benches``. Returns ``(counts per bench, [(bench, item_id, problems)])``."""
    counts: dict[str, int] = {}
    bad: list[tuple[str, str, list[str]]] = []
    for b in parse_benches(benches):
        rows = gt_rows(b, profile)
        counts[b] = len(rows)
        for r in rows:
            probs = payload_problems(task_from_row(r), r)
            if probs:
                bad.append((b, str(r["id"]), probs))
    return counts, bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pcharness.eval.bench.tasks",
                                 description="Build benchmark tasks from the original data and run the payload check.")
    ap.add_argument("--bench", default="all", help="comma list or 'all' (default)")
    ap.add_argument("--out", help="write the task records (JSONL, eval-side) here")
    ap.add_argument("--profile", help="data profile (default: configs/data.yaml)")
    ap.add_argument("--no-check", action="store_true", help="skip the payload check")
    a = ap.parse_args(argv)
    tasks = build_tasks(a.bench, a.profile)
    counts = Counter(t.bench for t in tasks)
    for b in parse_benches(a.bench):
        print(f"{b:13s} {counts[b]:6d}")
    print(f"{'total':13s} {len(tasks):6d}")
    if a.out:
        print(f"wrote {write_tasks(tasks, a.out)}")
    if not a.no_check:
        _, bad = check_all(a.bench, a.profile)
        for b, i, probs in bad[:20]:
            print(f"PAYLOAD {b}/{i}: {probs}")
        print(f"payload check: {len(bad)} problem task(s)")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
