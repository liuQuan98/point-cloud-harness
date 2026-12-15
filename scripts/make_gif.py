"""Turn a recorded run directory into an animated episode GIF (or MP4 / WebP), headless.

::

    EGL_PLATFORM=surfaceless python scripts/make_gif.py RUN_DIR --out episode.gif
    python scripts/make_gif.py RUN_DIR --out episode.mp4 --backend cpu      # video, CPU renderer (no EGL)

One dark dashboard per frame, four panels sharing the same grey:

- **top left, scene**: the task, then the scene from a fixed overview camera framed on the scene and every frustum
  drawn: the four starter views of the initial overview, the agent's camera path (one dot per view the model was
  shown, joined in order), the current view's frustum (a pyramid for perspective, a prism for orthographic views,
  anchored at the path point and interpolated during a move), the observer arrow of a situated task and, at the
  end, the grounded points in cyan with the answer. The answer is drawn in neutral colours (no red or green): a
  shipped sample's reference verdict is shown as plain grey text, never as a colour.
- **top right, agent**: model and reasoning effort; the total run time (wall clock since the run started) split into
  API time (model calls) and pch runtime (tools, rendering, harness); the image the model saw; a rolling
  plain-language feed of what the agent did and its memos; the operations so far as a compact table.
- **bottom left, progress**: 15 request slots (benchmark mode's request caps: 10 visible to the model, 11-15 warned to
  finish), one per LLM reply, coloured by tool family with one stripe per action of a multi-action reply (red:
  failed), with a legend and counters.
- **bottom right, tool call**: the current ``pch/1`` action(s) reduced to ``tool(key=value)`` and its result.

Nothing is executed and no model is called: the scene is loaded from the run's recorded scene id and rebuilt with
the recorded initial transform. The output format follows the ``--out`` suffix (``.gif``, ``.mp4``, ``.webp``).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# ---------------------------------------------------------------------------------------------- theme
W, H = 1280, 800                      # design size; --width scales the finished frames
M, G = 12, 10                         # outer margin, gap between panels
BOTTOM_H = 150
RIGHT_W = 440
PROG_W = 712
RADIUS = 10

BG = (9, 10, 13)
PANEL = (23, 25, 31)
EDGE = (40, 44, 54)
TEXT = (228, 231, 238)
DIM = (128, 134, 149)
FAINT = (78, 83, 97)
GHOST = (44, 48, 58)
ACCENT = (64, 142, 255)
GREEN = (88, 222, 128)
YELLOW = (240, 200, 80)
RED = (240, 84, 84)
ORANGE = (255, 166, 77)
STRING = (152, 214, 120)
PATH_RGB = (255, 196, 64)
FRUSTUM_RGB = (255, 240, 200)
EGO_RGB = (90, 160, 255)
#: the final answer is drawn in neutral colours: no red or green, which would read as a correctness verdict
ANSWER_RGB = (236, 239, 246)
GROUND_RGB = np.array([40, 205, 255], dtype=np.float64)

#: four-letter tags of the operations table
TAGS = {"start": "init", "view": "view", "candidate": "cand", "select": "sel", "measure": "meas", "edit": "edit",
        "answer": "ans"}
#: tool family -> (label, colour); order is the legend order
FAMILIES: dict[str, tuple[str, tuple[int, int, int]]] = {
    "start": ("start", (150, 156, 172)),
    "view": ("view", (88, 166, 255)),
    "candidate": ("candidate", (178, 132, 255)),
    "select": ("select", (64, 204, 192)),
    "measure": ("measure", (255, 166, 77)),
    "edit": ("edit", (240, 112, 176)),
    "answer": ("answer", ANSWER_RGB),
}
ERROR_RGB = RED
NOT_RUN_RGB = (70, 74, 86)

CUT_ABOVE_FLOOR_M = 1.9


def family(tool: str | None) -> str:
    """Tool family of a tool name (the colour of its progress box)."""
    t = str(tool or "")
    if t in ("", "initial view", "reply"):
        return "start"
    if t == "answer.final":
        return "answer"
    head = t.split(".", 1)[0]
    if head in ("measure", "relation"):
        return "measure"
    if head in ("edit", "scene"):
        return "edit"
    return head if head in FAMILIES else "view"


# ---------------------------------------------------------------------------------------------- fonts
_FONT_CACHE: dict[tuple[str, int], Any] = {}
_SANS = ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
         "C:/Windows/Fonts/segoeui.ttf", "/System/Library/Fonts/Helvetica.ttc"]
_BOLD = ["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "C:/Windows/Fonts/segoeuib.ttf"]
_MONO = ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
         "C:/Windows/Fonts/consola.ttf", "/System/Library/Fonts/Menlo.ttc"]
_MONO_B = ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
           "/usr/share/fonts/truetype/noto/NotoSansMono-Bold.ttf", "C:/Windows/Fonts/consolab.ttf"]


def font(kind: str, size: int) -> Any:
    """``kind`` in sans|bold|mono|monob; falls back to Pillow's default font."""
    key = (kind, size)
    if key not in _FONT_CACHE:
        cands = {"sans": _SANS, "bold": _BOLD + _SANS, "mono": _MONO, "monob": _MONO_B + _MONO}[kind]
        f = None
        for p in cands:
            if Path(p).is_file():
                try:
                    f = ImageFont.truetype(p, size)
                    break
                except OSError:
                    continue
        if f is None:
            try:
                f = ImageFont.load_default(size=size)
            except TypeError:  # pragma: no cover
                f = ImageFont.load_default()
        _FONT_CACHE[key] = f
    return _FONT_CACHE[key]


def wrap_px(draw: ImageDraw.ImageDraw, text: str, f: Any, width: int, max_lines: int | None = None) -> list[str]:
    """Greedy word wrap to ``width`` pixels (long words are split); the last kept line ends with '…' if cut."""
    words = " ".join(str(text).split()).split(" ")
    lines: list[str] = []
    cur = ""
    for w in words:
        t = f"{cur} {w}".strip()
        if draw.textlength(t, font=f) <= width:
            cur = t
            continue
        if cur:
            lines.append(cur)
        cur = w
        while draw.textlength(cur, font=f) > width and len(cur) > 1:
            k = len(cur)
            while k > 1 and draw.textlength(cur[:k], font=f) > width:
                k -= 1
            lines.append(cur[:k])
            cur = cur[k:]
    if cur:
        lines.append(cur)
    if max_lines is not None and len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = ellipsize(draw, lines[-1] + " …", f, width)
    return lines


def ellipsize(draw: ImageDraw.ImageDraw, text: str, f: Any, width: int) -> str:
    """``text`` cut to ``width`` pixels with a trailing '…'."""
    if draw.textlength(text, font=f) <= width:
        return text
    while text and draw.textlength(text + "…", font=f) > width:
        text = text[:-1]
    return text.rstrip() + "…"


# ---------------------------------------------------------------------------------------------- run -> steps
@dataclass
class Op:
    """One action (or the initial view) in compact form."""

    key: str
    tool: str
    family: str
    status: str
    call: str                     # tool(key=value, ...) in one line
    short: str                    # short call for the operations table
    outcome: str                  # short result
    narration: str                # plain-language sentence
    memo: str | None = None
    batch: str | None = None      # "1/2" for an action of a multi-action reply
    obs: str | None = None
    batch_id: str | None = None
    llm_s: float = 0.0            # cumulative API (model) time when this action's result was shown
    wall_s: float = 0.0           # cumulative wall-clock time since the run started, at the same moment
    llm_calls: int = 0
    tokens: int = 0
    req: int = 0                  # 1-based LLM request (reply) that proposed this action; 0 for the initial view


@dataclass
class Step:
    """One frame group: an image the model saw (or none) for an operation."""

    op: int                       # index into ops
    image: Path | None
    camera: Any | None
    variant: str = ""
    render_id: str = ""
    final: bool = False


@dataclass
class Episode:
    ops: list[Op]
    steps: list[Step]
    question: str
    answer: dict[str, Any] | None
    ego: dict[str, Any] | None
    verdict: str | None
    model: str
    effort: str
    root: Path
    bench: str = ""
    starter: list[Any] = field(default_factory=list)      # the cameras of the initial 4-view overview
    extra: dict[str, Any] = field(default_factory=dict)


def _cam(d: dict[str, Any] | None) -> Any | None:
    from pcharness.contracts import Camera

    try:
        return Camera.from_dict(d) if d else None
    except (KeyError, TypeError, ValueError):
        return None


def _num(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        s = f"{v:.2f}".rstrip("0").rstrip(".")
        return s if s not in ("-0", "") else "0"
    return str(v)


def _handle(h: Any) -> str:
    """``ps:1/c:19`` -> ``c:19`` (the proposal-set prefix is noise in a brief)."""
    s = str(h)
    return s.split("/", 1)[1] if s.startswith("ps:") and "/" in s else s


def brief_value(v: Any, depth: int = 0) -> str:
    """A compact one-line rendering of an argument value."""
    if isinstance(v, dict):
        if set(v) >= {"min", "max"}:
            return f"{brief_value(v['min'], depth + 1)}→{brief_value(v['max'], depth + 1)}"
        if "handle" in v:
            return _handle(v["handle"]) + (f":{v['role']}" if v.get("role") else "")
        items = [f"{k}={brief_value(x, depth + 1)}" for k, x in v.items()]
        return "{" + ", ".join(items[:3]) + (", …" if len(items) > 3 else "") + "}"
    if isinstance(v, (list, tuple)):
        if v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            return "[" + ",".join(_num(x) for x in v) + "]"
        parts = [brief_value(x, depth + 1) for x in v]
        if len(parts) > 3:
            parts = parts[:3] + [f"+{len(v) - 3}"]
        return "[" + " ".join(parts) + "]"
    if isinstance(v, str):
        if v.startswith("ps:"):
            return _handle(v)
        return f'"{v}"' if depth == 0 else v
    if v is None:
        return "null"
    return _num(v)


SKIP_ARGS = {"variants", "confidence", "grounding_mode"}


def call_parts(tool: str, args: dict[str, Any] | None) -> list[tuple[str, str]]:
    """``[(key, value_text)]`` of the arguments worth showing."""
    out = []
    for k, v in (args or {}).items():
        if k in SKIP_ARGS or v is None or v == [] or v == {}:
            continue
        if tool == "answer.final" and k == "grounding":
            v = [g for g in v if isinstance(g, dict)]
        out.append((k, brief_value(v)))
    return out


def outcome_text(card: Any) -> str:
    """A short result: error code, the key numbers of the result, or the new render."""
    st = card.status
    if st in ("error", "rejected"):
        return "✗ " + str(card.error_code or st).lower().replace("_", " ")
    if st == "not_run":
        return "– not run"
    res = card.result or {}
    tool = card.tool or ""
    bits: list[str] = []
    if tool == "answer.final":
        a = (card.args or {}).get("answer")
        return f'"{a}"' if a is not None else "answered"
    if "n_candidates" in res:
        bits.append(f"{res['n_candidates']} candidates")
    if isinstance(res.get("stats"), dict):
        bits.append(f"{len(res['stats'])} inspected")
    for k, lab in (("distance_m", "m"), ("height_m", "m")):
        if isinstance(res.get(k), (int, float)):
            bits.append(f"{_num(res[k])} {lab}")
    if res.get("relation") is not None and isinstance(res.get("holds"), bool):
        bits.append(f"{res['relation']}: {'yes' if res['holds'] else 'no'}")
    if isinstance(res.get("n_points"), int):
        bits.append(f"{res['n_points']:,} pts")
    if card.created and "n_candidates" not in res:
        bits.append(" ".join(_handle(c) for c in card.created[:2]))
    if res.get("render_id") and not bits:
        bits.append(str(res["render_id"]))
    if st == "empty":
        bits.append("empty")
    return " · ".join(bits) if bits else "ok"


def collect(run_dir: Path) -> Episode:
    """Operations, frame steps and context of a run (the GUI view-model's cards and plain-language sentences)."""
    from pcharness.gui.narrate import outcome_sentence, plain_card
    from pcharness.gui.viewmodel import WorkspaceModel
    from pcharness.runtime import RunReader

    reader = RunReader(run_dir)
    man = reader.manifest
    cfg = man.get("config") or {}
    events = list(reader.events())
    model = WorkspaceModel(reader.root, question=cfg.get("question") or None, ego=cfg.get("ego_pose"))
    model.apply_all(events)
    renders = reader.renders()
    comps = reader.composites()

    # clocks: wall time since run start and cumulative API latency at each observation; request number and
    # tokens at each proposed action; model name, reasoning effort and the starter cameras
    cum_s, calls, toks = 0.0, 0, 0
    at: dict[str, tuple[int, int]] = {}
    clock: dict[str, tuple[float, float, int, int]] = {}      # obs id -> (wall, api, calls, tokens)
    model_name, effort, view0 = "", "", None
    starter: list[Any] = []
    t0 = None
    t_end = None
    for e in events:
        t = getattr(e.type, "value", e.type)
        p = e.payload or {}
        ts = float(getattr(e, "t", 0.0) or 0.0)
        t0 = ts if t0 is None else t0
        if t == "llm_response":
            cum_s += float(p.get("latency_s") or 0.0)     # the whole call: retries and outage waits (wait_s) included
            calls += 1
            toks += int((p.get("usage") or {}).get("total_tokens") or 0)
            model_name = model_name or str(p.get("model") or "")
        elif t == "llm_request" and not effort:
            effort = str(p.get("reasoning_effort") or "")
        elif t == "action_proposed" and e.action_id:
            at[e.action_id] = (calls, toks)
        elif t == "render" and view0 is None:
            cam = _cam((p.get("record") or {}).get("camera"))
            if cam is not None and len(starter) < 4:
                starter.append(cam)
        elif t == "observation":
            oid = p.get("observation_id")
            if oid and oid not in clock:
                clock[oid] = (ts - t0, cum_s, calls, toks)
            if oid == "o:0" and view0 is None:
                view0 = _cam((p.get("view_state") or {}).get("camera"))
        elif t == "run_finished":
            t_end = ts - t0
    if t_end is None and t0 is not None and events:
        t_end = float(getattr(events[-1], "t", t0) or t0) - t0

    cards = model.card_list()
    ops: list[Op] = []
    steps: list[Step] = []
    for i, c in enumerate(cards):
        last = model.finished and i == len(cards) - 1
        tool = c.tool or ("initial view" if c.key == "o:0" else "reply")
        parts = call_parts(tool, c.args)
        call = f"{tool}(" + ", ".join(f"{k}={v}" for k, v in parts) + ")"
        short_args = " ".join(v for _, v in parts[:2])
        rq = at.get(c.key)
        ck = clock.get(c.observation_id or "", None)
        b = getattr(c, "batch_index", None)
        bn = getattr(c, "batch_len", None)
        op = Op(key=c.key, tool=tool, family=family(c.tool), status=c.status, call=call,
                short=(tool.split(".")[-1] + " " + short_args).strip(), outcome=outcome_text(c),
                narration=plain_card(c, model.handle_info, last), memo=c.memo,
                batch=f"{b}/{bn}" if b and bn and bn > 1 else None, obs=c.observation_id,
                batch_id=getattr(c, "batch_id", None) if b and bn and bn > 1 else None,
                llm_s=ck[1] if ck else 0.0, wall_s=ck[0] if ck else 0.0, llm_calls=ck[2] if ck else 0,
                tokens=ck[3] if ck else 0)
        prev_req = ops[-1].req if ops else 0
        if c.key == "o:0":
            op.req = 0
        elif rq is not None:
            op.req = rq[0]
        else:                                      # an unparsed reply is a request of its own
            op.req = prev_req + 1
        if ck is None and ops:                     # no observation of its own: keep the previous clock
            op.llm_s, op.wall_s, op.llm_calls, op.tokens = ops[-1].llm_s, ops[-1].wall_s, ops[-1].llm_calls, \
                ops[-1].tokens
        if c.key == "o:0":
            op.call, op.short, op.outcome = "observe(first_view)", "overview 4 views", "o:0"
        elif tool == "reply":                      # a reply the harness could not parse into an action
            op.call, op.short = "reply(unparsed)", "unparsed reply"
        ops.append(op)
        if c.status == "not_run":
            continue
        imgs = []
        if c.observation_id == "o:0" and "o:0" in comps:
            imgs.append((comps["o:0"], view0, "overview", "o:0"))
        for im in c.images:
            if im.variant == "composite":
                continue
            rec = renders.get(im.render_id)
            if rec is not None and im.path:
                imgs.append((reader.root / im.path, rec.camera, im.variant, im.render_id))
        # one view per render: prefer the marked variant (what the model reasons over)
        seen: dict[str, tuple] = {}
        for it in imgs:
            if it[3] not in seen or it[2] == "marked":
                seen[it[3]] = it
        imgs = list(seen.values())
        if not imgs:
            steps.append(Step(len(ops) - 1, None, None, final=c.tool == "answer.final"))
        for p, cam, var, rid in imgs:
            steps.append(Step(len(ops) - 1, p, cam, var, rid))
    oc = reader.outcome() or {}
    answer = None
    if oc.get("outcome") == "answer":
        try:
            answer = json.loads((reader.root / str(oc.get("answer_path") or "artifacts/answer.json"))
                                .read_text(encoding="utf-8"))
        except (OSError, ValueError):
            answer = None
    if steps and not any(s.final for s in steps):
        ops.append(Op("end", "run.end", "start", "ok", "run.end()", "end", oc.get("outcome") or "stopped",
                      outcome_sentence(oc) if oc else "The run did not finish.",
                      req=ops[-1].req if ops else 0))
        steps.append(Step(len(ops) - 1, None, None, final=True))
    for o in ops:                                     # the final answer and the end carry the whole run
        if o.family == "answer" or o.key == "end":
            o.llm_s, o.wall_s, o.llm_calls, o.tokens = cum_s, max(t_end or 0.0, cum_s), calls, toks
    from pcharness.cli.samples import expected_verdict

    v = expected_verdict(reader.root)       # (text, correct): only the text is shown, never coloured by correctness
    verdict = v[0] if v else None
    q = cfg.get("question") or str(cfg.get("task") or "").strip().splitlines()[0:1]
    if isinstance(q, list):
        q = q[0] if q else ""
    bench = str(((cfg.get("benchmark") or {}).get("name")) or "")
    model_name = str(man.get("model") or "") or model_name   # the run's ``model`` field (shipped samples keep only it)
    effort = effort or str(cfg.get("reasoning_effort") or "")
    return Episode(ops, steps, str(q), answer, cfg.get("ego_pose"), verdict, model_name or "agent", effort,
                   reader.root, bench, starter=starter)


# ---------------------------------------------------------------------------------------------- scene
def load_scene_state(run_dir: Path) -> Any:
    """The run's initial scene state (dataset scene + recorded transform). Exits with the scene problem if the
    dataset scene is not available."""
    from pcharness.cli.samples import scene_problem
    from pcharness.cli.session import load_store
    from pcharness.runtime import RunReader
    from pcharness.scene import SceneStore
    from pcharness.scene.transform import reconstruct_initial

    problem = scene_problem(run_dir)
    if problem:
        raise SystemExit(f"make_gif: {problem}")
    man = RunReader(run_dir).manifest
    scene_id = (man.get("scene") or {}).get("scene_id")
    if not scene_id or scene_id == "fake":
        raise SystemExit("make_gif: the run has no dataset scene to draw")
    try:
        store = load_store(scene_id)
    except Exception as e:  # noqa: BLE001  (dataset missing or misconfigured)
        raise SystemExit(f"make_gif: cannot load scene {scene_id}: {e}") from e
    rebuilt, warning = reconstruct_initial(store.scene, man, (man.get("scene") or {}).get("geometry_fingerprint"))
    if warning:
        print(f"make_gif: warning: {warning}", file=sys.stderr)
    return SceneStore(rebuilt, seed=0).state if rebuilt is not store.scene else store.state


#: the scene box path points are pulled into (set by build_frames): (lo, hi)
_CLAMP: dict[str, np.ndarray] = {}


def path_point(cam: Any, diag: float) -> np.ndarray:
    """Where a view is drawn: the eye, pulled along the eye->target ray to at most ``0.12 * diag`` outside the scene
    box (a distant eye would otherwise shrink the overview), and at most ``diag / 3`` from an orthographic target."""
    eye, tgt = np.asarray(cam.eye, float), np.asarray(cam.target, float)
    d = eye - tgt
    n = float(np.linalg.norm(d))
    if n <= 0:
        return tgt
    if cam.projection != "perspective":
        eye = tgt + d / n * min(n, diag / 3.0)
    if "lo" in _CLAMP:
        pad = 0.12 * diag
        lo, hi = _CLAMP["lo"] - pad, _CLAMP["hi"] + pad
        if not ((eye >= lo).all() and (eye <= hi).all()):
            a, b = 0.0, 1.0                      # bisection on t: tgt + t * (eye - tgt) inside the padded box
            for _ in range(30):
                m = (a + b) / 2
                q = tgt + m * (eye - tgt)
                if (q >= lo).all() and (q <= hi).all():
                    a = m
                else:
                    b = m
            eye = tgt + a * (eye - tgt)
    return eye


def overview_camera(lo: np.ndarray, hi: np.ndarray, extra: np.ndarray, width: int, height: int,
                    toward: np.ndarray | None) -> Any:
    """A perspective camera 55 deg above the horizon that frames the cut scene box and every ``extra`` point."""
    from pcharness.contracts import Camera
    from pcharness.render import cameras

    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    pois = np.vstack([corners, extra]) if len(extra) else corners
    centre = (pois.min(axis=0) + pois.max(axis=0)) / 2.0
    az = math.atan2(toward[1], toward[0]) if toward is not None and np.linalg.norm(toward[:2]) > 1e-6 \
        else math.radians(225.0)
    el = math.radians(55.0)
    fwd = -np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    radius = float(np.max(np.linalg.norm(pois - centre, axis=1))) or 1.0
    fov = 45.0

    def make(dist: float) -> Any:
        return Camera("perspective", tuple(centre - fwd * dist), tuple(centre), (0.0, 0.0, 1.0), fov, None,
                      width, height, 0.05, max(200.0, dist * 4))

    def fits(cam: Any) -> bool:
        uv, depth, _ = cameras.project(cam, pois)
        m = 0.03
        return bool((depth > 0).all() and (uv[:, 0] >= width * m).all() and (uv[:, 0] <= width * (1 - m)).all()
                    and (uv[:, 1] >= height * m).all() and (uv[:, 1] <= height * (1 - m)).all())

    dist = radius / math.sin(math.radians(fov / 2.0))
    cam = make(dist)
    for _ in range(40):
        if fits(cam):
            for _ in range(40):
                c2 = make(dist * 0.95)
                if not fits(c2):
                    break
                cam, dist = c2, dist * 0.95
            break
        dist *= 1.1
        cam = make(dist)
    return cam


def render_overview(state: Any, cam: Any, cut: Any, backend: str) -> tuple[np.ndarray, np.ndarray]:
    """``(rgb, ids)`` of the overview on the panel colour; ``o3d`` falls back to ``cpu``."""
    from pcharness.render import Renderer, RenderOpts

    opts = RenderOpts(point_size_px=2.0, background=tuple(c / 255.0 for c in PANEL), crop=cut)
    if backend in ("o3d", "auto"):
        try:
            _, img = Renderer(cam.width, cam.height, backend="o3d").render(state, cam, opts)
            return img["rgb"], img["ids"]
        except Exception as e:  # noqa: BLE001
            print(f"make_gif: Open3D offscreen rendering unavailable ({e}); using the CPU renderer",
                  file=sys.stderr)
    _, img = Renderer(cam.width, cam.height, backend="cpu").render(state, cam, opts)
    return img["rgb"], img["ids"]


def _proj(cam: Any, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from pcharness.render import cameras

    uv, depth, _ = cameras.project(cam, np.atleast_2d(np.asarray(pts, float)))
    return uv, depth > 0


# ---------------------------------------------------------------------------------------------- frusta
@dataclass
class Pose:
    """A camera drawn on the overview: apex (the path point), forward/up unit vectors, projection, field of view."""

    apex: np.ndarray
    fwd: np.ndarray
    up: np.ndarray
    persp: bool
    fov_deg: float
    aspect: float


def cam_pose(cam: Any, diag: float) -> Pose:
    eye, tgt = np.asarray(cam.eye, float), np.asarray(cam.target, float)
    f = tgt - eye
    f = f / (np.linalg.norm(f) or 1.0)
    u = np.asarray(cam.up, float)
    u = u - f * float(np.dot(u, f))
    if np.linalg.norm(u) < 1e-6:
        u = np.array([0.0, 0.0, 1.0]) - f * f[2]
    u = u / (np.linalg.norm(u) or 1.0)
    return Pose(path_point(cam, diag), f, u, cam.projection == "perspective", float(cam.fov_v_deg or 60.0),
                float(cam.width) / float(cam.height or 1))


def pose_lerp(a: Pose, b: Pose, t: float) -> Pose:
    """In-between pose for a camera move (normalised lerp of the axes)."""
    f = a.fwd + (b.fwd - a.fwd) * t
    f = f / (np.linalg.norm(f) or 1.0)
    u = a.up + (b.up - a.up) * t
    u = u - f * float(np.dot(u, f))
    u = u / (np.linalg.norm(u) or 1.0)
    return Pose(a.apex + (b.apex - a.apex) * t, f, u, b.persp if t > 0.5 else a.persp,
                a.fov_deg + (b.fov_deg - a.fov_deg) * t, a.aspect + (b.aspect - a.aspect) * t)


def frustum_geom(p: Pose, size: float) -> tuple[np.ndarray, np.ndarray]:
    """``(segments[n,2,3], image_rect[4,3])``: a pyramid for a perspective view, a short prism with parallel edges
    for an orthographic one, anchored at the drawn path point so it is always on the overview."""
    r = np.cross(p.fwd, p.up)
    if p.persp:
        hh = size * math.tan(math.radians(min(p.fov_deg, 100.0)) / 2.0)
        hw = hh * p.aspect
        c = p.apex + p.fwd * size
        rect = np.array([c + r * hw + p.up * hh, c - r * hw + p.up * hh, c - r * hw - p.up * hh, c + r * hw - p.up * hh])
        segs = [[p.apex, q] for q in rect] + [[rect[i], rect[(i + 1) % 4]] for i in range(4)]
    else:
        hh = size * 0.42
        hw = hh * p.aspect
        near = np.array([p.apex + r * hw + p.up * hh, p.apex - r * hw + p.up * hh, p.apex - r * hw - p.up * hh,
                         p.apex + r * hw - p.up * hh])
        rect = near + p.fwd * size
        segs = [[near[i], rect[i]] for i in range(4)] + [[near[i], near[(i + 1) % 4]] for i in range(4)] + \
            [[rect[i], rect[(i + 1) % 4]] for i in range(4)]
    # a small tick on the top edge says which way is up in the image
    top = (rect[0] + rect[1]) / 2.0
    segs.append([top, top + p.up * size * 0.18])
    return np.array(segs), rect


def frustum_size(diag: float) -> float:
    return float(min(1.0, max(0.3, diag * 0.085)))


# ---------------------------------------------------------------------------------------------- overlays (2x)
def draw_overlay(base: Image.Image, view: Any, pts: list[np.ndarray], frusta: list[tuple[Pose, tuple, float]],
                 diag: float, moving: np.ndarray | None, ego: dict[str, Any] | None, floor_z: float,
                 pulse: float = 0.0, starter: list[tuple[np.ndarray, int]] | None = None) -> Image.Image:
    """Camera path, frusta ``(pose, rgba, line width)``, starter-view dots ``(point, alpha)`` and the observer
    arrow, drawn at 2x on a transparent layer and composited (anti-aliased)."""
    S = 2
    layer = Image.new("RGBA", (base.width * S, base.height * S), (0, 0, 0, 0))
    glow = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    d, g = ImageDraw.Draw(layer), ImageDraw.Draw(glow)
    size = frustum_size(diag)
    for pose, rgba, w in frusta:                   # frusta first: the path dots sit on top of their apexes
        segs, rect = frustum_geom(pose, size)
        uv, ok = _proj(view, np.vstack([segs.reshape(-1, 3), rect]))
        uv = uv * S
        n = len(segs) * 2
        if ok[n:].all():
            d.polygon([tuple(q) for q in uv[n:]], fill=rgba[:3] + (int(rgba[3] * 0.22),))
        for k in range(0, n, 2):
            if ok[k] and ok[k + 1]:
                d.line([tuple(uv[k]), tuple(uv[k + 1])], fill=rgba, width=int(w * S))
    for q, alpha in starter or []:
        uv, ok = _proj(view, np.array([q]))
        if ok[0]:
            x, y = uv[0] * S
            r = 4 * S
            d.ellipse([x - r, y - r, x + r, y + r], fill=PANEL + (alpha,), outline=FRUSTUM_RGB + (alpha,), width=2 * S)
    allp = list(pts) + ([moving] if moving is not None else [])
    if allp:
        uv, ok = _proj(view, np.array(allp))
        uv = uv * S
        n = len(allp)
        for i in range(1, n):
            if ok[i - 1] and ok[i]:
                a = 110 + int(145 * i / max(1, n - 1))
                d.line([tuple(uv[i - 1]), tuple(uv[i])], fill=PATH_RGB + (a,), width=3 * S)
        for i, (p, good) in enumerate(zip(uv, ok)):
            if not good:
                continue
            head = i == n - 1
            r = (7 if head else 4) * S
            if head:
                rr = r + int((6 + 6 * pulse) * S)
                g.ellipse([p[0] - rr, p[1] - rr, p[0] + rr, p[1] + rr], fill=PATH_RGB + (120,))
            d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=PATH_RGB + (255,), outline=PANEL + (255,),
                      width=S)
    if ego:
        p = np.array([ego["position"][0], ego["position"][1], floor_z + 1.0])
        yaw = math.radians(float(ego["yaw_deg"]))
        f = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        s = np.array([-f[1], f[0], 0.0])
        tip = p + 0.8 * f
        q = np.array([p, tip, tip - 0.25 * f + 0.15 * s, tip - 0.25 * f - 0.15 * s])
        uv, ok = _proj(view, q)
        if ok.all():
            uv = uv * S
            g.ellipse([uv[0][0] - 16 * S, uv[0][1] - 16 * S, uv[0][0] + 16 * S, uv[0][1] + 16 * S],
                      fill=EGO_RGB + (90,))
            d.line([tuple(uv[0]), tuple(uv[1])], fill=EGO_RGB + (255,), width=4 * S)
            d.polygon([tuple(uv[1]), tuple(uv[2]), tuple(uv[3])], fill=EGO_RGB + (255,))
            d.ellipse([uv[0][0] - 6 * S, uv[0][1] - 6 * S, uv[0][0] + 6 * S, uv[0][1] + 6 * S], fill=EGO_RGB + (255,))
    glow = glow.filter(ImageFilter.GaussianBlur(6 * S))
    merged = Image.alpha_composite(glow, layer).resize(base.size, Image.LANCZOS)
    out = base.convert("RGBA")
    out.alpha_composite(merged)
    return out.convert("RGB")


# ---------------------------------------------------------------------------------------------- chrome
@dataclass
class Layout:
    scene: tuple[int, int, int, int]
    right: tuple[int, int, int, int]
    prog: tuple[int, int, int, int]
    call: tuple[int, int, int, int]
    scene_img: tuple[int, int, int, int]
    agent_img: tuple[int, int, int, int]


def task_text(question: str, width: int) -> tuple[Any, int, list[str]]:
    """``(font, line height, lines)`` of the task: the largest size (17 to 13 px) that fits in three lines; a longer
    task keeps every line at 13 px (the header grows, the text is never cut)."""
    d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    for size in (17, 16, 15, 14, 13):
        f = font("sans", size)
        lines = wrap_px(d, question, f, width)
        if len(lines) <= 3:
            return f, size + 4, lines
    return f, 17, lines


def header_height(question: str) -> int:
    """Height of the scene panel's task header (title row + every task line)."""
    lw = W - 2 * M - G - RIGHT_W
    _, lh, lines = task_text(question, lw - 30)
    return max(74, 32 + lh * len(lines) + 8)


def layout(header_h: int = 74) -> Layout:
    top_h = H - 2 * M - G - BOTTOM_H
    lw = W - 2 * M - G - RIGHT_W
    scene = (M, M, M + lw, M + top_h)
    right = (M + lw + G, M, W - M, M + top_h)
    prog = (M, H - M - BOTTOM_H, M + PROG_W, H - M)
    call = (M + PROG_W + G, H - M - BOTTOM_H, W - M, H - M)
    scene_img = (scene[0] + 2, scene[1] + header_h, scene[2] - 2, scene[3] - 2)
    iw = RIGHT_W - 28
    ih = round(iw * 0.62)
    agent_img = (right[0] + 14, right[1] + 66, right[0] + 14 + iw, right[1] + 66 + ih)
    return Layout(scene, right, prog, call, scene_img, agent_img)


def chrome(L: Layout) -> Image.Image:
    """The static background: four rounded panels drawn at 2x and downsampled (anti-aliased corners)."""
    S = 2
    im = Image.new("RGB", (W * S, H * S), BG)
    d = ImageDraw.Draw(im)
    for box in (L.scene, L.right, L.prog, L.call):
        x0, y0, x1, y1 = (v * S for v in box)
        d.rounded_rectangle([x0, y0, x1, y1], radius=RADIUS * S, fill=PANEL, outline=EDGE, width=S)
    return im.resize((W, H), Image.LANCZOS)


def title(d: ImageDraw.ImageDraw, x: int, y: int, text: str, extra: str = "") -> None:
    """Section title with the blue accent bar (as in the reference style)."""
    d.rounded_rectangle([x, y + 2, x + 3, y + 16], radius=1, fill=ACCENT)
    d.text((x + 10, y), text, fill=TEXT, font=font("bold", 14))
    if extra:
        tw = d.textlength(text, font=font("bold", 14))
        d.text((x + 18 + tw, y + 1), extra, fill=DIM, font=font("sans", 13))


def fit_into(path: Path | None, w: int, h: int) -> Image.Image | None:
    if path is None:
        return None
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            s = min(w / im.width, h / im.height)
            return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    except OSError:
        return None


def rounded_paste(frame: Image.Image, img: Image.Image, x: int, y: int, r: int = 8) -> None:
    mask = Image.new("L", (img.width * 2, img.height * 2), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, img.width * 2 - 1, img.height * 2 - 1], radius=r * 2, fill=255)
    frame.paste(img, (x, y), mask.resize(img.size, Image.LANCZOS))


def chip(d: ImageDraw.ImageDraw, x: int, y: int, text: str, fg: tuple, bg: tuple, f: Any = None,
         anchor_right: bool = False) -> int:
    """A small rounded label; returns its width."""
    f = f or font("mono", 12)
    tw = int(d.textlength(text, font=f))
    if anchor_right:
        x -= tw + 12
    d.rounded_rectangle([x, y, x + tw + 12, y + 19], radius=5, fill=bg)
    d.text((x + 6, y + 2), text, fill=fg, font=f)
    return tw + 12


def fmt_time(s: float) -> tuple[str, str]:
    m, sec = divmod(max(0.0, s), 60.0)
    return f"{int(m)}:{int(sec):02d}", f".{int((sec % 1) * 100):02d}"


def mix(a: tuple, b: tuple, t: float) -> tuple[int, int, int]:
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))


# ---------------------------------------------------------------------------------------------- panels
def draw_scene_header(d: ImageDraw.ImageDraw, L: Layout, ep: Episode) -> None:
    x0, y0, x1, _ = L.scene
    title(d, x0 + 14, y0 + 10, "TASK", ep.bench)
    f, lh, lines = task_text(ep.question, x1 - x0 - 30)
    for i, ln in enumerate(lines):
        d.text((x0 + 16, y0 + 32 + i * lh), ln, fill=TEXT, font=f)


def draw_scene_legend(d: ImageDraw.ImageDraw, L: Layout, ep: Episode, grounded: bool) -> None:
    x0, _, x1, y1 = L.scene
    items = [(PATH_RGB, "agent camera path"), (FRUSTUM_RGB, "current view")]
    if ep.ego:
        items.append((EGO_RGB, "observer"))
    if grounded:
        items.append((tuple(int(c) for c in GROUND_RGB), "answer points"))
    x = x1 - 14
    f = font("sans", 12)
    for col, lab in reversed(items):
        tw = d.textlength(lab, font=f)
        x -= tw
        d.text((x, y1 - 24), lab, fill=DIM, font=f)
        x -= 14
        d.ellipse([x, y1 - 19, x + 8, y1 - 11], fill=col)
        x -= 14


def draw_answer_card(frame: Image.Image, L: Layout, ep: Episode, text: str) -> None:
    x0, _, x1, y1 = L.scene
    d = ImageDraw.Draw(frame, "RGBA")
    f = font("sans", 17)
    lines = wrap_px(d, text, f, x1 - x0 - 150, 3)
    fv = font("sans", 13)
    vlines = wrap_px(d, str(ep.verdict), fv, x1 - x0 - 140, 3) if ep.verdict else []
    h = 22 + 22 * len(lines) + 18 * len(vlines) + (2 if vlines else 0)
    bx0, by1 = x0 + 14, y1 - 40
    d.rounded_rectangle([bx0, by1 - h, x1 - 14, by1], radius=8, fill=PANEL + (235,), outline=ANSWER_RGB + (255,),
                        width=2)
    chip(d, bx0 + 12, by1 - h + 12, "ANSWER", PANEL, ANSWER_RGB, font("bold", 12))
    for i, ln in enumerate(lines):
        d.text((bx0 + 100, by1 - h + 10 + i * 22), ln, fill=TEXT, font=f)
    for i, ln in enumerate(vlines):            # the sample's verdict: plain grey text, never a correctness colour
        d.text((bx0 + 100, by1 - h + 12 + len(lines) * 22 + i * 18), ln, fill=DIM, font=fv)


def draw_right(frame: Image.Image, d: ImageDraw.ImageDraw, L: Layout, ep: Episode, k: int, img: Image.Image | None,
               img_tag: str, type_frac: float, blink: bool, clock_t: float = 1.0) -> None:
    x0, y0, x1, y1 = L.right
    op = ep.ops[k]
    # header: model + effort | total run time (cumulative), split into API time and pch runtime
    d.text((x0 + 14, y0 + 10), ep.model, fill=TEXT, font=font("bold", 19))
    mw = d.textlength(ep.model, font=font("bold", 19))
    if ep.effort:
        d.text((x0 + 22 + mw, y0 + 16), ep.effort, fill=DIM, font=font("sans", 12))
    prev = ep.ops[k - 1] if k > 0 else None
    pw_, pa_ = (prev.wall_s, prev.llm_s) if prev else (0.0, 0.0)
    wall = pw_ + (max(op.wall_s, pw_) - pw_) * clock_t
    api = pa_ + (max(op.llm_s, pa_) - pa_) * clock_t
    wall = max(wall, api)
    pch = wall - api
    big, small = fmt_time(wall)
    fb, fs = font("monob", 24), font("mono", 14)
    sw = d.textlength(small, font=fs)
    bw = d.textlength(big, font=fb)
    d.text((x1 - 14 - sw, y0 + 15), small, fill=GREEN, font=fs)
    d.text((x1 - 14 - sw - bw, y0 + 6), big, fill=GREEN, font=fb)
    lab = "total"
    d.text((x1 - 22 - sw - bw - d.textlength(lab, font=font("sans", 11)), y0 + 15), lab, fill=FAINT,
           font=font("sans", 11))
    # split: API (model calls) | pch runtime (tools, rendering, harness)
    f12, m12 = font("sans", 12), font("mono", 12)
    ty = y0 + 38
    a_txt, p_txt = "".join(fmt_time(api)), "".join(fmt_time(pch))
    d.ellipse([x0 + 15, ty + 4, x0 + 23, ty + 12], fill=ACCENT)
    d.text((x0 + 29, ty - 1), "API", fill=DIM, font=f12)
    d.text((x0 + 29 + d.textlength("API", font=f12) + 8, ty), a_txt, fill=TEXT, font=m12)
    rt = x1 - 14
    pw = d.textlength(p_txt, font=m12)
    d.text((rt - pw, ty), p_txt, fill=TEXT, font=m12)
    lx = rt - pw - 8 - d.textlength("pch runtime", font=f12)
    d.text((lx, ty - 1), "pch runtime", fill=DIM, font=f12)
    d.ellipse([lx - 14, ty + 4, lx - 6, ty + 12], fill=YELLOW)
    bx0, bx1, by = x0 + 14, x1 - 14, y0 + 55
    d.rounded_rectangle([bx0, by, bx1, by + 4], radius=2, fill=GHOST)
    if wall > 0:
        split = bx0 + (bx1 - bx0) * api / wall
        d.rounded_rectangle([bx0, by, bx1, by + 4], radius=2, fill=YELLOW)
        if split > bx0 + 1:
            d.rounded_rectangle([bx0, by, split, by + 4], radius=2, fill=ACCENT)
    # agent view
    ax0, ay0, ax1, ay1 = L.agent_img
    d.rounded_rectangle([ax0, ay0, ax1, ay1], radius=8, fill=(16, 17, 22))
    if img is not None:
        rounded_paste(frame, img, ax0 + (ax1 - ax0 - img.width) // 2, ay0 + (ay1 - ay0 - img.height) // 2)
    else:
        msg = "no new image this step"
        d.text(((ax0 + ax1) / 2 - d.textlength(msg, font=font("sans", 13)) / 2, (ay0 + ay1) / 2 - 8), msg,
               fill=FAINT, font=font("sans", 13))
    dd = ImageDraw.Draw(frame, "RGBA")
    chip(dd, ax0 + 8, ay1 - 27, "model's view", TEXT, (10, 11, 14, 190), font("sans", 11))
    if img_tag:
        chip(dd, ax1 - 8, ay1 - 27, img_tag, TEXT, (10, 11, 14, 190), font("mono", 11), anchor_right=True)

    # reasoning feed (rolling, stdout-like)
    fy = ay1 + 12
    ops_rows = 5
    ops_h = 24 + ops_rows * 19
    feed_bottom = y1 - ops_h - 14
    title(d, x0 + 14, fy, "agent log")
    f = font("mono", 12)
    lh = 16
    width = x1 - x0 - 34
    entries: list[tuple[str, tuple, str]] = []
    for j in range(0, k + 1):
        o = ep.ops[j]
        cur = j == k
        txt = re.sub(r"^The model sent \d+ actions in one reply: ", "", o.narration)
        txt = re.sub(r"^\(\d+/\d+\) ", "", txt)
        if cur and type_frac < 1.0:
            txt = txt[: max(1, int(len(txt) * type_frac))]
        entries.append(("$ " if cur else "  ", TEXT if cur else DIM, txt))
        if o.memo and (not cur or type_frac >= 1.0):
            entries.append(("# ", YELLOW if cur else mix(YELLOW, PANEL, 0.45), "memo: " + o.memo))
    lines: list[tuple[str, tuple]] = []
    for pre, col, txt in entries:
        for i, ln in enumerate(wrap_px(d, txt, f, width - 16)):
            lines.append(((pre if i == 0 else "  ") + ln, col))
    n_fit = max(1, (feed_bottom - (fy + 24)) // lh)
    lines = lines[-n_fit:]
    y = fy + 24
    for i, (ln, col) in enumerate(lines):
        fade = 0.0 if len(lines) < n_fit else max(0.0, 0.55 - 0.55 * i / 2) if i < 2 else 0.0
        c = mix(col, PANEL, fade)
        if ln.startswith("$ "):
            d.text((x0 + 16, y), "›", fill=ACCENT, font=f)
            d.text((x0 + 16 + 14, y), ln[2:], fill=c, font=f)
        else:
            d.text((x0 + 16 + 14, y), ln[2:], fill=c, font=f)
        y += lh
    if type_frac < 1.0 and blink and lines:
        last = lines[-1][0][2:]
        cx = x0 + 30 + d.textlength(last, font=f)
        d.rectangle([cx + 2, y - lh + 2, cx + 9, y - 3], fill=TEXT)

    # operations table
    oy = y1 - ops_h - 10
    d.line([(x0 + 14, oy - 6), (x1 - 14, oy - 6)], fill=EDGE, width=1)
    title(d, x0 + 14, oy, "operations", f"{sum(1 for o in ep.ops[: k + 1] if o.key != 'o:0')}/"
                                       f"{sum(1 for o in ep.ops if o.key != 'o:0')}")
    rows = list(range(max(0, k - ops_rows + 1), k + 1))
    ry = oy + 24
    fm, fmb = font("mono", 12), font("monob", 12)
    for j in rows:
        o = ep.ops[j]
        cur = j == k
        if cur:
            d.rounded_rectangle([x0 + 10, ry - 2, x1 - 10, ry + 17], radius=4, fill=(33, 37, 47))
        col = FAMILIES[o.family][1]
        if o.status in ("error", "rejected"):
            col = ERROR_RGB
        tag = "rply" if o.tool == "reply" else TAGS.get(o.family, o.family[:4])
        d.text((x0 + 16, ry), tag, fill=col if cur else mix(col, PANEL, 0.25), font=fmb)
        sx = x0 + 56
        ow = 150
        short = ellipsize(d, o.short, fm, x1 - x0 - 56 - ow - 24)
        d.text((sx, ry), short, fill=TEXT if cur else DIM, font=fm)
        ocol = RED if o.outcome.startswith("✗") else (ANSWER_RGB if o.family == "answer" else (YELLOW if cur else FAINT))
        oc = ellipsize(d, o.outcome, fm, ow - 16)
        d.text((x1 - 14 - ow, ry), "▸", fill=ocol, font=fm)
        d.text((x1 - 14 - ow + 14, ry), oc, fill=ocol, font=fm)
        ry += 19


def draw_icon(d: ImageDraw.ImageDraw, fam: str, x: float, y: float, s: float, col: tuple, failed: bool = False) -> None:
    """A tiny line icon of a tool family centred in the ``s`` x ``s`` box at ``(x, y)``."""
    cx, cy, r = x + s / 2, y + s / 2, s * 0.26
    w = max(2, int(s // 11))
    if failed:
        d.line([(cx - r, cy - r), (cx + r, cy + r)], fill=col, width=w + 1)
        d.line([(cx + r, cy - r), (cx - r, cy + r)], fill=col, width=w + 1)
    elif fam == "view":                           # an eye
        d.arc([cx - r * 1.4, cy - r * 1.1, cx + r * 1.4, cy + r * 1.3], 200, 340, fill=col, width=w)
        d.arc([cx - r * 1.4, cy - r * 1.3, cx + r * 1.4, cy + r * 1.1], 20, 160, fill=col, width=w)
        d.ellipse([cx - r * 0.4, cy - r * 0.4, cx + r * 0.4, cy + r * 0.4], fill=col)
    elif fam == "candidate":                      # 2x2 masks
        q = r * 0.85
        for dx in (-1, 1):
            for dy in (-1, 1):
                d.rounded_rectangle([cx + dx * q * 0.15 - (q if dx < 0 else 0), cy + dy * q * 0.15 - (q if dy < 0 else 0),
                                     cx + dx * q * 0.15 + (q if dx > 0 else 0), cy + dy * q * 0.15 + (q if dy > 0 else 0)],
                                    radius=max(1, int(q / 4)), fill=col)
    elif fam == "select":                         # a pointer
        d.polygon([(cx - r * 0.7, cy - r), (cx + r * 0.9, cy + r * 0.1), (cx + r * 0.05, cy + r * 0.3),
                   (cx - r * 0.3, cy + r * 1.1)], fill=col)
    elif fam == "measure":                        # a ruler
        d.line([(cx - r * 1.2, cy + r * 0.6), (cx + r * 1.2, cy + r * 0.6)], fill=col, width=w)
        for t in (-1.2, -0.4, 0.4, 1.2):
            d.line([(cx + r * t, cy + r * 0.6), (cx + r * t, cy - r * (0.6 if t in (-1.2, 1.2) else 0.1))], fill=col,
                   width=w)
    elif fam == "edit":                           # a pencil stroke
        d.line([(cx - r, cy + r), (cx + r, cy - r)], fill=col, width=w + 2)
    elif fam == "answer":                         # a check mark
        d.line([(cx - r, cy), (cx - r * 0.2, cy + r * 0.8), (cx + r * 1.1, cy - r * 0.8)], fill=col, width=w + 1,
               joint="curve")
    else:                                         # start: play
        d.polygon([(cx - r * 0.6, cy - r), (cx + r, cy), (cx - r * 0.6, cy + r)], fill=col)


#: the request budget drawn in the progress panel: the model-visible cap and the hidden ceiling (requests past the
#: visible cap come with a warning to finish), benchmark mode's REQUEST_CAP / HARD_REQUEST_CAP
#: Benchmark mode's request caps (the benchmark runner's ``max_requests`` 10 shown to the model, ``--hard-max-requests``
#: 15). Kept as literals: the evaluator is optional and nothing outside it may import it.
SOFT_CAP, HARD_CAP = 10, 15


def draw_progress(d: ImageDraw.ImageDraw, L: Layout, ep: Episode, k: int) -> None:
    x0, y0, x1, y1 = L.prog
    acts = [o for o in ep.ops]
    done = k + 1
    cur_req = acts[k].req
    n_req = max([o.req for o in acts] + [0])
    n_slots = max(HARD_CAP, n_req)
    title(d, x0 + 14, y0 + 10, "progress", f"request {cur_req} / {n_req}" + (f"  ·  cap {SOFT_CAP}+{HARD_CAP - SOFT_CAP}"
                                                                          if n_slots == HARD_CAP else ""))
    legend_w = 170
    bx0, bx1 = x0 + 16, x1 - legend_w - 22
    gap = 6
    start_w = 18
    box = int((bx1 - bx0 - start_w - gap - (n_slots - 1) * gap) / n_slots)
    by = y0 + 44
    # start marker (the initial overview, not a request)
    o0 = acts[0]
    sc = FAMILIES["start"][1] if done else GHOST
    d.rounded_rectangle([bx0, by, bx0 + start_w, by + box], radius=4, fill=sc if k == 0 else mix(sc, PANEL, 0.3))
    cy = by + box / 2
    d.polygon([(bx0 + 5, cy - 6), (bx0 + 14, cy), (bx0 + 5, cy + 6)], fill=PANEL)
    if k == 0:
        d.rounded_rectangle([bx0 - 3, by - 3, bx0 + start_w + 3, by + box + 3], radius=6, outline=TEXT, width=2)
    sx0 = bx0 + start_w + gap

    def slot_x(i: int) -> float:                  # 1-based request slot
        return sx0 + (i - 1) * (box + gap)

    # the warned zone: requests past the model-visible cap
    warn_col = mix(YELLOW, PANEL, 0.45)
    if n_slots >= SOFT_CAP + 1:
        zx0, zx1 = slot_x(SOFT_CAP + 1), slot_x(min(n_slots, HARD_CAP)) + box
        d.line([(zx0, by + box + 7), (zx1, by + box + 7)], fill=warn_col, width=2)
        d.line([(zx0, by + box + 4), (zx0, by + box + 7)], fill=warn_col, width=2)
        d.line([(zx1 - 1, by + box + 4), (zx1 - 1, by + box + 7)], fill=warn_col, width=2)
        lab = "warned to finish"
        d.text((zx1 - d.textlength(lab, font=font("sans", 11)), by + box + 11), lab, fill=warn_col,
               font=font("sans", 11))
    for i in (1, 5, SOFT_CAP):
        if i <= n_slots:
            t = str(i)
            d.text((slot_x(i) + box / 2 - d.textlength(t, font=font("mono", 10)) / 2, by + box + 9), t, fill=FAINT,
                   font=font("mono", 10))
    for i in range(1, n_slots + 1):
        x = slot_x(i)
        members = [j for j, o in enumerate(acts) if o.req == i and o.key not in ("o:0", "end")]
        rad = max(3, box // 5)
        if not members or members[0] >= done:
            if i <= n_req:                         # a later request of this run
                d.rounded_rectangle([x, by, x + box, by + box], radius=rad, outline=GHOST, width=1)
                if len(members) == 1:
                    draw_icon(d, acts[members[0]].family, x, by, box, GHOST)
            else:                                  # capacity the run did not use
                dc = warn_col if i > SOFT_CAP else FAINT
                for t in range(0, box + 1, 4):
                    d.rectangle([x + t, by, x + t + 1, by + 1], fill=dc)
                    d.rectangle([x + t, by + box - 1, x + t + 1, by + box], fill=dc)
                    d.rectangle([x, by + t, x + 1, by + t + 1], fill=dc)
                    d.rectangle([x + box - 1, by + t, x + box, by + t + 1], fill=dc)
            continue
        n = len(members)
        tile = Image.new("RGB", (box * 2, box * 2), PANEL)
        td = ImageDraw.Draw(tile)
        for m, j in enumerate(members):           # one stripe per action of the reply
            o = acts[j]
            col = FAMILIES[o.family][1]
            if o.status in ("error", "rejected"):
                col = ERROR_RGB
            elif o.status == "not_run":
                col = NOT_RUN_RGB
            fill = (col if j == k else mix(col, PANEL, 0.22)) if j < done else mix(col, PANEL, 0.8)
            td.rectangle([round(m * 2 * box / n), 0, round((m + 1) * 2 * box / n) - (2 if m < n - 1 else 0),
                          2 * box], fill=fill)
        mask = Image.new("L", tile.size, 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, 2 * box - 1, 2 * box - 1], radius=2 * rad, fill=255)
        tile, mask = tile.resize((box, box), Image.LANCZOS), mask.resize((box, box), Image.LANCZOS)
        img = getattr(d, "_image", None)
        if img is not None:
            img.paste(tile, (int(x), int(by)), mask)
        else:
            d.rounded_rectangle([x, by, x + box, by + box], radius=rad, fill=tile.getpixel((1, box // 2)))
        if n == 1:
            o = acts[members[0]]
            draw_icon(d, o.family, x, by, box, PANEL, o.status in ("error", "rejected"))
        if k in members:
            d.rounded_rectangle([x - 3, by - 3, x + box + 3, by + box + 3], radius=rad + 3, outline=TEXT, width=2)
    # counters line
    op = acts[k]
    stats = [("LLM calls", str(op.llm_calls)), ("tokens", f"{op.tokens / 1000:.1f}k"),
             ("views", str(sum(1 for s in ep.steps if s.image is not None and s.op <= k)))]
    sx = bx0
    for lab, val in stats:
        d.text((sx, y1 - 24), lab, fill=FAINT, font=font("sans", 12))
        sx += d.textlength(lab, font=font("sans", 12)) + 6
        d.text((sx, y1 - 25), val, fill=TEXT, font=font("mono", 13))
        sx += d.textlength(val, font=font("mono", 13)) + 22
    # legend at the side
    lx = x1 - legend_w
    d.line([(lx - 10, y0 + 14), (lx - 10, y1 - 14)], fill=EDGE, width=1)
    counts: dict[str, int] = {}
    errs = 0
    for o in acts[:done]:
        if o.status in ("error", "rejected"):
            errs += 1
        else:
            counts[o.family] = counts.get(o.family, 0) + 1
    present = [fk for fk in FAMILIES if any(o.family == fk for o in acts)]
    items = [(FAMILIES[fk][1], FAMILIES[fk][0], counts.get(fk, 0)) for fk in present]
    if any(o.status in ("error", "rejected") for o in acts):
        items.append((ERROR_RGB, "failed", errs))
    items.append((GHOST, "pending", len(acts) - done))
    ly = y0 + 12
    rowh = min(19, (y1 - y0 - 20) // max(1, len(items)))
    for col, lab, cnt in items:
        if lab == "pending":
            d.rounded_rectangle([lx, ly + 3, lx + 10, ly + 13], radius=2, outline=FAINT, width=1)
        else:
            d.rounded_rectangle([lx, ly + 3, lx + 10, ly + 13], radius=2, fill=col)
        d.text((lx + 18, ly), lab, fill=DIM, font=font("sans", 12))
        s = str(cnt)
        d.text((x1 - 16 - d.textlength(s, font=font("mono", 12)), ly), s, fill=TEXT if cnt else FAINT,
               font=font("mono", 12))
        ly += rowh


def draw_call(d: ImageDraw.ImageDraw, L: Layout, ep: Episode, k: int) -> None:
    x0, y0, x1, y1 = L.call
    op = ep.ops[k]
    title(d, x0 + 14, y0 + 10, "tool call")
    meta = " · ".join(b for b in (op.key if op.key not in ("o:0", "end") else "", op.obs or "",
                                   f"batch {op.batch}" if op.batch else "") if b)
    if meta:
        d.text((x1 - 14 - d.textlength(meta, font=font("mono", 12)), y0 + 12), meta, fill=FAINT, font=font("mono", 12))
    # the whole reply of a batch: the actions sharing this observation
    group = [j for j, o in enumerate(ep.ops) if op.batch_id and o.batch_id == op.batch_id] or [k]
    fm, fmb = font("mono", 14), font("monob", 14)
    y = y0 + 40
    ln = 1
    maxw = x1 - x0 - 60
    for j in group:
        o = ep.ops[j]
        cur = j == k
        dim = 0.0 if cur else 0.55
        d.text((x0 + 16, y), str(ln), fill=FAINT, font=font("mono", 12))
        x = x0 + 38
        col = FAMILIES[o.family][1]
        tool = o.tool if o.key != "o:0" else "observe"
        d.text((x, y), tool, fill=mix(col, PANEL, dim), font=fmb)
        x += d.textlength(tool, font=fmb)
        d.text((x, y), "(", fill=mix(DIM, PANEL, dim), font=fm)
        x += d.textlength("(", font=fm)
        args = o.call[o.call.index("(") + 1: -1] if "(" in o.call else ""
        parts = [p for p in _split_top(args)]
        wrapped = 0
        for pi, p in enumerate(parts):
            key, eq, val = p.partition("=")
            seg = [(key + "=", mix(DIM, PANEL, dim)), (val, mix(_val_col(val), PANEL, dim))] if eq else \
                [(p, mix(TEXT, PANEL, dim))]
            if pi < len(parts) - 1:
                seg.append((", ", mix(DIM, PANEL, dim)))
            wseg = sum(d.textlength(s, font=fm) for s, _ in seg)
            if x + wseg > x0 + 38 + maxw:
                if wrapped >= (1 if len(group) > 1 else 2) or y + 22 > y1 - 60:
                    d.text((x, y), "…", fill=mix(DIM, PANEL, dim), font=fm)
                    x += d.textlength("…", font=fm)
                    break
                y += 20
                wrapped += 1
                x = x0 + 58
            for s, c in seg:
                s2 = ellipsize(d, s, fm, x0 + 38 + maxw - x) if s is seg[-1][0] else s
                d.text((x, y), s2, fill=c, font=fm)
                x += d.textlength(s2, font=fm)
        d.text((x, y), ")", fill=mix(DIM, PANEL, dim), font=fm)
        y += 22
        ln += 1
        if y > y1 - 60:
            break
    # result line
    ocol = RED if op.outcome.startswith("✗") else (ANSWER_RGB if op.family == "answer" else GREEN)
    y += 4
    d.text((x0 + 16, y + 1), str(ln), fill=FAINT, font=font("mono", 12))
    d.text((x0 + 38, y), "→", fill=ocol, font=fm)
    d.text((x0 + 60, y), ellipsize(d, op.outcome, fm, maxw - 24), fill=ocol, font=fm)
    if op.memo and y + 24 < y1 - 16:
        d.text((x0 + 16, y + 25), str(ln + 1), fill=FAINT, font=font("mono", 12))
        d.text((x0 + 38, y + 24), ellipsize(d, "# " + op.memo, font("mono", 13), maxw), fill=mix(YELLOW, PANEL, 0.2),
               font=font("mono", 13))


def _split_top(s: str) -> list[str]:
    """Split ``k=v, k=v`` at top-level commas (not inside brackets or quotes)."""
    out, depth, cur, q = [], 0, "", False
    for ch in s:
        if ch == '"':
            q = not q
        if not q and ch in "[{(":
            depth += 1
        elif not q and ch in "]})":
            depth -= 1
        if ch == "," and depth == 0 and not q:
            out.append(cur.strip())
            cur = ""
            continue
        cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def _val_col(v: str) -> tuple:
    if v.startswith('"'):
        return STRING
    if v[:1].isdigit() or v[:1] in "-[":
        return ORANGE
    return TEXT


# ---------------------------------------------------------------------------------------------- frames
def build_frames(run_dir: Path, backend: str = "o3d", hold_ms: int = 2400, tween: int = 6, tween_ms: int = 80,
                 final_ms: int = 5000) -> tuple[list[Image.Image], list[int]]:
    """Frames at the design size and their durations (ms)."""
    from pcharness.contracts import Box

    ep = collect(run_dir)
    if not ep.steps:
        raise SystemExit("make_gif: the run has no steps")
    L = layout(header_height(ep.question))
    state = load_scene_state(run_dir)
    xyz = np.asarray(state.xyz, float)
    floor_z = float(np.percentile(xyz[:, 2], 1.0))
    lo = np.percentile(xyz, 0.5, axis=0)
    hi = np.percentile(xyz, 99.5, axis=0)
    top = min(hi[2], floor_z + CUT_ABOVE_FLOOR_M) if hi[2] - floor_z > CUT_ABOVE_FLOOR_M + 0.3 else hi[2] + 0.01
    lo[2], hi[2] = floor_z - 0.05, top
    diag = float(np.linalg.norm(hi - lo))
    _CLAMP["lo"], _CLAMP["hi"] = lo.copy(), hi.copy()
    cut = Box(tuple(np.min(xyz, axis=0) - 0.01), (float(np.max(xyz[:, 0]) + 0.01), float(np.max(xyz[:, 1]) + 0.01),
                                                    float(top)))
    starter = [cam_pose(c, diag) for c in ep.starter]
    poses = {id(st): cam_pose(st.camera, diag) for st in ep.steps if st.camera is not None and st.render_id != "o:0"}
    pts_all = [ps.apex for ps in poses.values()]
    centre = (lo + hi) / 2.0
    toward = (np.mean(pts_all, axis=0) - centre) if pts_all else None
    # the overview frames the scene box and every frustum that will be drawn (starter views included)
    fsize = frustum_size(diag)
    extra = [v for ps in list(poses.values()) + starter for v in frustum_geom(ps, fsize)[0].reshape(-1, 3)]
    sw, sh = L.scene_img[2] - L.scene_img[0], L.scene_img[3] - L.scene_img[1] - 30
    view = overview_camera(lo, hi, np.array(extra) if extra else np.zeros((0, 3)), sw, sh, toward)
    base_rgb, ids = render_overview(state, view, cut, backend)
    base = Image.fromarray(base_rgb)
    ground = None
    ans = ep.answer or {}
    gids = []
    for g in ans.get("grounding") or []:
        if g.get("point_ids"):
            try:
                gids.append(np.load(ep.root / g["point_ids"], allow_pickle=False).astype(np.int64))
            except (OSError, ValueError):
                pass
    if gids:
        mask = np.isin(ids, np.concatenate(gids)) & (ids >= 0)
        grown = mask.copy()
        grown[1:] |= mask[:-1]
        grown[:-1] |= mask[1:]
        grown[:, 1:] |= mask[:, :-1]
        grown[:, :-1] |= mask[:, 1:]
        arr = base_rgb.astype(np.float64)
        arr[~grown] = 0.55 * arr[~grown] + 0.45 * np.array(PANEL)        # dim the rest so the answer pops
        arr[grown] = 0.2 * arr[grown] + 0.8 * GROUND_RGB
        ground = Image.fromarray(arr.astype(np.uint8))

    bg = chrome(L)
    agent_w, agent_h = L.agent_img[2] - L.agent_img[0], L.agent_img[3] - L.agent_img[1]
    img_cache: dict[Path, Image.Image | None] = {}

    def agent_image(p: Path | None) -> Image.Image | None:
        if p not in img_cache:
            img_cache[p] = fit_into(p, agent_w, agent_h)
        return img_cache[p]

    def frame(k: int, left: Image.Image, img: Image.Image | None, tag: str, type_frac: float, blink: bool,
              answer_text: str | None = None, grounded: bool = False, clock_t: float = 1.0) -> Image.Image:
        fr = bg.copy()
        sx0, sy0 = L.scene_img[0], L.scene_img[1]
        fr.paste(left, (sx0 + (L.scene_img[2] - L.scene_img[0] - left.width) // 2, sy0))
        d = ImageDraw.Draw(fr)
        draw_scene_header(d, L, ep)
        draw_scene_legend(d, L, ep, grounded)
        draw_right(fr, d, L, ep, k, img, tag, type_frac, blink, clock_t)
        draw_progress(d, L, ep, k)
        draw_call(d, L, ep, k)
        if answer_text:
            draw_answer_card(fr, L, ep, answer_text)
        return fr

    frames: list[Image.Image] = []
    durs: list[int] = []
    shown: list[np.ndarray] = []
    pose_prev: Pose | None = None
    img_prev: Image.Image | None = None
    tag_prev = ""
    n_views = sum(1 for s in ep.steps if s.image is not None)
    k_view = 0
    last_op = -1
    starter_on = False                              # bright while the initial overview is on screen

    def overlay(img0: Image.Image, cur: Pose | None, moving: np.ndarray | None = None, pulse: float = 0.0,
                path: list[np.ndarray] | None = None) -> Image.Image:
        fr = [(ps, FRUSTUM_RGB + ((230,) if starter_on else (70,)), 2.0 if starter_on else 1.0) for ps in starter]
        if cur is not None:
            fr.append((cur, FRUSTUM_RGB + (240,), 2.0))
        dots = [(ps.apex, 255 if starter_on else 110) for ps in starter]
        return draw_overlay(img0, view, shown if path is None else path, fr, diag, moving, ep.ego, floor_z, pulse,
                            dots)

    for s in ep.steps:
        new_op = s.op != last_op
        last_op = s.op
        if s.final:
            starter_on = False
            text = f"{ans['answer']}" if ans.get("answer") is not None else ep.ops[s.op].narration
            for t in range(1, tween + 1):          # type the final sentence before the answer card lands
                frames.append(frame(s.op, overlay(base, pose_prev), img_prev, tag_prev, t / (tween + 1), t % 2 == 0,
                                    clock_t=t / (tween + 1)))
                durs.append(tween_ms)
            frames.append(frame(s.op, overlay(ground or base, None), img_prev, tag_prev, 1.0, False, answer_text=text,
                                grounded=bool(gids)))
            durs.append(final_ms)
            continue
        is_start = s.render_id == "o:0"
        starter_on = is_start
        cur = poses.get(id(s))
        img = agent_image(s.image) if s.image is not None else None
        tag = tag_prev
        if img is not None:
            k_view += 1
            tag = f"{s.render_id} · {s.variant} · {k_view}/{n_views}"
        src = pose_prev
        if cur is not None and src is None and starter:   # the first move starts from the nearest starter view
            src = min(starter, key=lambda ps: float(np.linalg.norm(ps.apex - cur.apex)))
        n_tw = tween if (new_op or (cur is not None and src is not None)) else 0
        for t in range(1, n_tw + 1):
            frac = t / (n_tw + 1)
            ease = 0.5 - 0.5 * math.cos(math.pi * frac)
            if cur is not None and src is not None:
                mid = pose_lerp(src, cur, ease)
                left = overlay(base, mid, moving=mid.apex, pulse=frac)
            else:
                left = overlay(base, pose_prev)
            frames.append(frame(s.op, left, img_prev, tag_prev, frac if new_op else 1.0, t % 2 == 0,
                                clock_t=ease if new_op else 1.0))
            durs.append(tween_ms)
        if cur is not None:
            shown.append(cur.apex)
            pose_prev = cur
        if img is not None:
            img_prev, tag_prev = img, tag
        frames.append(frame(s.op, overlay(base, None if is_start else pose_prev), img_prev, tag_prev, 1.0, False))
        durs.append(hold_ms)
    return frames, durs


# ---------------------------------------------------------------------------------------------- output
def _fixed_colours() -> list[tuple[int, int, int]]:
    cols = [BG, PANEL, EDGE, TEXT, DIM, FAINT, GHOST, ACCENT, GREEN, YELLOW, RED, ORANGE, STRING, PATH_RGB,
            FRUSTUM_RGB, EGO_RGB, tuple(int(c) for c in GROUND_RGB), NOT_RUN_RGB, (33, 37, 47), (16, 17, 22)]
    cols += [c for _, c in FAMILIES.values()]
    cols += [mix(c, PANEL, 0.18) for _, c in FAMILIES.values()]
    out: list[tuple[int, int, int]] = []
    for c in cols:
        if c not in out:
            out.append(c)
    return out


def save_gif(frames: list[Image.Image], durs: list[int], out: Path, colors: int = 255) -> int:
    """One shared palette (theme colours exact, the rest median-cut over sampled frames), no dithering."""
    step = max(1, len(frames) // 14)
    sample = [f.resize((f.width // 2, f.height // 2)) for f in frames[::step]]
    mosaic = Image.new("RGB", (sample[0].width, sample[0].height * len(sample)))
    for i, f in enumerate(sample):
        mosaic.paste(f, (0, i * f.height))
    fixed = _fixed_colours()
    colors = min(colors, 255)                     # index 255 is the transparent "unchanged" pixel
    n_free = max(16, colors - len(fixed))
    pal = mosaic.quantize(colors=n_free, method=Image.Quantize.MEDIANCUT)
    entries = pal.getpalette()[: 3 * n_free] + [v for c in fixed for v in c]
    entries += [0] * (768 - len(entries))
    pal.putpalette(entries[:768])
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    # frame deltas: a pixel equal to the previous frame becomes the transparent index, so each frame stores only
    # what changed (the ticking clock and the moving camera no longer force a full-frame rewrite)
    tidx = 255
    ent = q[0].getpalette()[:765] + [255, 0, 255]
    out_frames = []
    prev = None
    for im in q:
        a = np.asarray(im)
        if prev is None:
            fr = Image.fromarray(a, "P")
        else:
            b = a.copy()
            b[a == prev] = tidx
            fr = Image.fromarray(b, "P")
        fr.putpalette(ent)
        out_frames.append(fr)
        prev = a
    out.parent.mkdir(parents=True, exist_ok=True)
    out_frames[0].save(out, format="GIF", save_all=True, append_images=out_frames[1:], duration=durs, loop=0,
                       optimize=False, disposal=1, transparency=tidx)
    return out.stat().st_size


def save_video(frames: list[Image.Image], durs: list[int], out: Path, fps: int = 12) -> int:
    """MP4 (OpenCV) or animated WebP (Pillow), full colour."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".webp":
        frames[0].save(out, format="WEBP", save_all=True, append_images=frames[1:], duration=durs, loop=0,
                       quality=88, method=4)
        return out.stat().st_size
    try:
        import cv2
    except ImportError:
        raise SystemExit("make_gif: MP4 output needs OpenCV (pip install opencv-python); use a .gif or .webp --out") from None

    w, h = frames[0].size
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not vw.isOpened():
        raise SystemExit(f"make_gif: OpenCV cannot write {out}")
    for f, ms in zip(frames, durs):
        bgr = np.asarray(f)[:, :, ::-1]
        for _ in range(max(1, round(ms * fps / 1000))):
            vw.write(bgr)
    vw.release()
    return out.stat().st_size


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="make_gif.py", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="a run directory (events.jsonl, run.json, renders/)")
    ap.add_argument("--out", default=None, help="output path: .gif (default RUN_DIR/episode.gif), .mp4 or .webp")
    ap.add_argument("--width", type=int, default=W, help=f"frame width in pixels (design size {W}x{H})")
    ap.add_argument("--backend", default="o3d", choices=("o3d", "cpu"), help="overview renderer")
    ap.add_argument("--hold-ms", type=int, default=2400, help="how long each step is held")
    ap.add_argument("--tween", type=int, default=6, help="camera-move/typing frames per step (0: none)")
    ap.add_argument("--max-mb", type=float, default=8.0, help="GIF: fewer colours are used until it fits")
    args = ap.parse_args(argv)
    run = Path(args.run_dir)
    if not (run / "events.jsonl").is_file():
        print(f"make_gif: no events.jsonl in {run}", file=sys.stderr)
        return 1
    try:
        frames, durs = build_frames(run, args.backend, args.hold_ms, max(0, args.tween))
    except SystemExit as e:
        print(e, file=sys.stderr)
        return 1
    if args.width and args.width != W:
        h = round(H * args.width / W)
        frames = [f.resize((args.width, h), Image.LANCZOS) for f in frames]
    out = Path(args.out) if args.out else run / "episode.gif"
    if out.suffix.lower() in (".mp4", ".webp"):
        size = save_video(frames, durs, out)
        ok = True
    else:
        size = 0
        for colors in (255, 192, 128, 96):
            size = save_gif(frames, durs, out, colors)
            if size <= args.max_mb * 1e6:
                break
        ok = size <= args.max_mb * 1e6
    print(f"make_gif: {out} ({len(frames)} frames, {frames[0].width}x{frames[0].height}, {size / 1e6:.2f} MB)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
