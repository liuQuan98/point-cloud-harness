"""Headless view-model of the GUI workspace: engine events -> chat, step timeline, badges, budget meter,
approval card, control state and agent-camera data.

No Open3D, no threads: :class:`WorkspaceModel.apply` consumes one :class:`~pcharness.contracts.Event`
at a time, in ``seq`` order, from a live engine bus (posted to the GUI main thread) or from a run directory
(:class:`ReplayModel`, playback only). The same event stream gives the same model, so a replay reproduces the live
timeline card for card (:meth:`WorkspaceModel.cards_snapshot`).

Cards: one :class:`StepCard` per action (``action_proposed`` .. ``observation``), keyed by ``action_id``. The initial
view before ``o:0`` is card ``o:0``; events with ``action_id: null`` attach to the open card (an unparseable reply has
no ``action_id``); an unsolicited observation with no open card gets its own card.

Agent camera data comes only from ``render`` and ``view_changed`` events: the current agent view
(:attr:`WorkspaceModel.agent_view`), every render record (:attr:`WorkspaceModel.renders`) and the trail of render
poses (:attr:`WorkspaceModel.trail`). Nothing here ever reaches the engine.
"""

from __future__ import annotations

import json
import textwrap
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from pcharness.contracts import Event, EventType, RunState

T = EventType
S = RunState
TERMINAL = frozenset({S.CANCELLED, S.FINISHED, S.FAILED})


# ------------------------------------------------------------------------------------------------ records

@dataclass
class CardImage:
    """One agent-visible image of a card: render ID, variant and the PNG path relative to the run dir."""

    render_id: str
    variant: str
    path: str | None
    width: int
    height: int


@dataclass
class StepCard:
    """One timeline card (one action).

    ``status``: ``proposed`` -> ``running`` -> ``ok`` | ``empty`` | ``error``; ``rejected`` (validation failed);
    ``awaiting_approval`` while a destructive command waits; ``not_run`` (a batch action that was not run).
    ``images`` are the observation's agent-visible images (thumbnails), ``renders`` every render the action produced,
    ``approval`` the request and its resolution."""

    key: str
    actor: str | None = None
    tool: str | None = None
    args: dict[str, Any] | None = None
    memo: str | None = None
    raw: str | None = None
    status: str = "proposed"
    error_code: str | None = None
    error_message: str | None = None
    created: list[str] = field(default_factory=list)
    renders: list[str] = field(default_factory=list)
    images: list[CardImage] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    observation_id: str | None = None
    scene_rev: int | None = None
    state_changed: bool = False
    approval: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    first_seq: int = 0
    #: Action batches: the reply's ``b:n``, this action's 1-based place and the reply's
    #: length (None for a one-action reply); ``reason`` of a ``not_run`` action.
    batch_id: str | None = None
    batch_index: int | None = None
    batch_len: int | None = None
    reason: str | None = None
    #: Renders of this action that were not attached to the observation (``not_shown``, the reply's image budget):
    #: addressable by the agent, but never seen by it.
    not_shown: list[str] = field(default_factory=list)

    @property
    def badge(self) -> str:
        """``E`` error/rejected, ``W`` warnings, ``A`` awaiting approval, else empty."""
        if self.status in ("error", "rejected"):
            return "E"
        if self.status == "awaiting_approval":
            return "A"
        return "W" if self.warnings else ""

    def title(self) -> str:
        """One-line card summary for the timeline list."""
        b = f"[{self.badge}] " if self.badge else ""
        who = "" if self.actor in (None, "agent") else f"{self.actor}: "
        obs = f" -> {self.observation_id}" if self.observation_id else ""
        made = f" +{','.join(self.created)}" if self.created else ""
        imgs = f" [{len(self.images)} img]" if self.images else ""
        err = f" {self.error_code}" if self.error_code else ""
        return f"{b}{self.key} {who}{self.tool or '?'} {self.status}{err}{made}{imgs}{obs}"

    def sentence(self, info: dict[str, Any] | None = None, run_over: bool = False) -> str:
        """The plain-English one-liner of this card (:func:`pcharness.gui.narrate.describe_card`)."""
        from pcharness.gui.narrate import describe_card

        return describe_card(self, info, run_over)

    def line(self, info: dict[str, Any] | None = None, run_over: bool = False) -> str:
        """Timeline list entry: badge, key and the plain-English sentence (raw JSON only in the detail panel)."""
        b = f"[{self.badge}] " if self.badge else ""
        imgs = f" [{len(self.images)} img]" if self.images else ""
        return f"{b}{self.key}  {self.sentence(info, run_over)}{imgs}"

    def to_dict(self) -> dict[str, Any]:
        """JSON form (used by :meth:`WorkspaceModel.cards_snapshot`)."""
        return asdict(self)


@dataclass
class ChatEntry:
    """One chat line: ``role`` is ``task`` | ``human`` | ``agent`` (final answer) | ``system``."""

    role: str
    text: str
    seq: int
    hint: dict[str, Any] | None = None


@dataclass
class ApprovalCard:
    """A pending destructive command (``approval_requested`` payload): token, kind, summary, payload, tool."""

    token: str
    kind: str
    summary: str
    payload: dict[str, Any]
    tool: str | None
    action_id: str | None

    def lines(self, info: dict[str, Any] | None = None) -> list[str]:
        """Plain-language text of the card: what will change, which object (name/label/handle, point count), by
        how much and in which frame, and the working-copy/undo sentence
        (:func:`pcharness.gui.narrate.approval_text`). The raw payload belongs behind a details expander."""
        from pcharness.gui.narrate import approval_text

        return approval_text(self.kind, self.payload, self.tool, info)

    def raw(self) -> str:
        """The raw request as JSON (for the details expander)."""
        return json.dumps({"token": self.token, "kind": self.kind, "tool": self.tool, "payload": self.payload},
                          indent=1)


@dataclass
class BudgetMeter:
    """Requests and images left (from ``budget`` events and observation budget blocks) and tokens used."""

    requests_left: int | None = None
    images_left: int | None = None
    requests_used: int = 0
    images_sent: int = 0
    total_tokens: int = 0
    must_finalize: bool = False

    def text(self) -> str:
        """Short meter text."""
        r = "-" if self.requests_left is None else str(self.requests_left)
        i = "-" if self.images_left is None else str(self.images_left)
        fin = "  MUST FINALIZE" if self.must_finalize else ""
        return f"requests left {r} | images left {i} | used {self.requests_used} req, {self.total_tokens} tok{fin}"


@dataclass
class TrailEntry:
    """One agent render pose: ``render_id``, the ``Camera`` dict, the card key and the render's ``scene_rev``."""

    render_id: str
    camera: dict[str, Any]
    card_key: str
    scene_rev: int


@dataclass(frozen=True)
class ControlState:
    """Which controls are enabled. ``approve``/``deny`` are shown only with a pending approval; ``settings`` (track,
    edit, reasoning effort) are editable only before a run starts."""

    run: bool = False
    step: bool = False
    pause: bool = False
    resume: bool = False
    cancel: bool = False
    approve: bool = False
    deny: bool = False
    send: bool = False
    manual: bool = False
    settings: bool = False
    scrub: bool = False

    def enabled(self) -> list[str]:
        """Names of the enabled controls."""
        return [k for k, v in asdict(self).items() if v]


def controls_for(state: RunState | str | None, *, busy: bool = False, pending_approval: bool = False,
                 has_llm: bool = True, mode: str | None = None, replay: bool = False) -> ControlState:
    """Control state for a run state.

    - ``state``: the engine's :class:`RunState` (None or ``IDLE`` before a run exists).
    - ``busy``: the worker thread is running an agent loop or a step (requests may be in flight).
    - ``pending_approval``: an approval card is open. ``has_llm``: an LLM backend is configured (Run/Step).
    - ``mode``: ``None`` (nothing started), ``"agent"`` or ``"manual"``: a run is driven by one or the other.
    - ``replay``: playback of a run dir: only the timeline scrubber is enabled.
    """
    if replay:
        return ControlState(scrub=True)
    s = S(state) if state is not None else S.IDLE
    if s in TERMINAL or s == S.CANCEL_REQUESTED:
        return ControlState()
    agent_ok = has_llm and mode in (None, "agent")
    manual_ok = mode in (None, "manual")
    if s == S.IDLE:
        return ControlState(run=agent_ok and not busy, step=agent_ok and not busy, send=True,
                            manual=manual_ok and not busy, settings=not busy, cancel=busy)
    if s == S.RUNNING:
        return ControlState(run=agent_ok and not busy, step=agent_ok and not busy, pause=mode == "agent",
                            cancel=True, send=True, manual=manual_ok and not busy)
    if s == S.PAUSE_REQUESTED:
        return ControlState(resume=True, cancel=True, send=True)
    if s == S.PAUSED:
        return ControlState(resume=True, cancel=True, send=True, run=agent_ok and not busy, step=agent_ok and not busy)
    if s == S.WAITING_FOR_APPROVAL:
        return ControlState(approve=pending_approval, deny=pending_approval, cancel=True, send=True,
                            pause=mode == "agent")
    return ControlState()  # pragma: no cover


#: Non-ASCII characters seen in GUI text (narrate templates, outcome/approval text, model text) -> ASCII. Open3D's
#: GUI font has no glyph for most of them and draws "?".
ASCII_MAP: dict[str, str] = {
    "\u2014": "-", "\u2013": "-", "\u2012": "-", "\u2011": "-", "\u2010": "-", "\u2212": "-", "\u2015": "-",
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'", "\u00b4": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"', "\u2033": '"', "\u00ab": '"', "\u00bb": '"',
    "\u2026": "...", "\u00d7": "x", "\u00b0": " deg", "\u2192": "->", "\u2190": "<-", "\u2194": "<->",
    "\u21d2": "=>", "\u2264": "<=", "\u2265": ">=", "\u2260": "!=", "\u2248": "~", "\u00b1": "+/-",
    "\u00b7": ".", "\u2022": "*", "\u00b5": "u", "\u03bc": "u", "\u00b2": "^2", "\u00b3": "^3", "\u00a0": " ",
    "\u2009": " ", "\u202f": " ", "\u2002": " ", "\u2003": " ", "\u200b": "", "\ufeff": "", "\u2713": "v",
    "\u2717": "x", "\u00a9": "(c)", "\u00ae": "(R)", "\u2122": "(TM)", "\u00bd": "1/2", "\u00bc": "1/4",
    "\u00be": "3/4", "\u221e": "inf", "\u0394": "delta", "\u03b1": "alpha", "\u03b8": "theta",
}
_ASCII_TABLE = str.maketrans(ASCII_MAP)


def ascii_text(text: Any) -> str:
    """``text`` made safe for Open3D's GUI font (pure ASCII): typographic dashes, quotes, ellipsis, ``x``,
    degrees, arrows etc. via :data:`ASCII_MAP`; accented letters lose their accent (NFKD); tabs become spaces; any
    other non-ASCII character becomes ``?``. Newlines are kept."""
    s = str(text).translate(_ASCII_TABLE).replace("\t", "    ")
    if s.isascii():
        return s
    out = []
    for ch in s:
        if ch.isascii():
            out.append(ch)
            continue
        base = "".join(c for c in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(c))
        out.append(base if base and base.isascii() else "?")
    return "".join(out)


def fit_line(text: Any, max_chars: int) -> str:
    """One display line of at most ``max_chars`` characters (ASCII): the first line of ``text``, cut with ``...``
    when longer (a timeline line; the full sentence is in the card detail)."""
    lines = ascii_text(text).splitlines()
    s = lines[0] if lines else ""
    n = max(4, int(max_chars))
    return s if len(s) <= n else s[: n - 3].rstrip() + "..."


def wrap(text: str, width: int = 64) -> list[str]:
    """Hard-wrap ``text`` for a GUI label (Open3D labels do not wrap); keeps explicit newlines. The text is made
    ASCII first (:func:`ascii_text`)."""
    out: list[str] = []
    for para in ascii_text(text).splitlines() or [""]:
        out += textwrap.wrap(para, width) or [""]
    return out


# ------------------------------------------------------------------------------------------------ model

def _parse_raw(raw: Any) -> tuple[dict[str, Any] | None, str]:
    """``(envelope dict or None, display text)`` from an ``action_proposed`` raw value."""
    if isinstance(raw, dict):
        return raw, json.dumps(raw, separators=(",", ":"))
    text = str(raw)
    try:
        from pcharness.runtime.protocol import parse_action

        return parse_action(text).to_dict(), text
    except Exception:  # noqa: BLE001  (invalid replies are shown as text)
        return None, text


class WorkspaceModel:
    """The GUI workspace state built from events (see the module docstring).

    Public state: ``cards`` (ordered dict key -> :class:`StepCard`), ``chat``, ``budget``, ``pending_approval``,
    ``state`` (:class:`RunState`), ``renders`` (render_id -> ``{"record": dict, "paths": dict}``), ``trail``,
    ``agent_view`` (latest ``view_changed`` payload), ``scene_rev``/``membership_rev``, ``outcome``, counters
    ``n_errors``/``n_warnings`` (badges), ``llm_in_flight``, ``scene_changes`` (bumps on every commit; the 3D view
    refreshes when it changes) and ``last_seq``.
    """

    def __init__(self, run_root: str | Path | None = None, *, question: str | None = None,
                 ego: dict[str, Any] | None = None) -> None:
        """``question`` / ``ego``: what ``run.json`` recorded (replay; a pack may backfill the question of runs made
        before ``run_started`` carried it); the events override them when they carry their own."""
        self.run_root = Path(run_root) if run_root is not None else None
        self.cards: dict[str, StepCard] = {}
        self.chat: list[ChatEntry] = []
        self.budget = BudgetMeter()
        self.pending_approval: ApprovalCard | None = None
        self.state: RunState = S.IDLE
        self.run_id: str | None = None
        self.scene_id: str | None = None
        self.track: str | None = None
        self.edit: bool | None = None
        self.renders: dict[str, dict[str, Any]] = {}
        self.trail: list[TrailEntry] = []
        self.agent_view: dict[str, Any] | None = None
        self.scene_rev = 0
        self.membership_rev = 0
        self.scene_changes = 0
        self.outcome: dict[str, Any] | None = None
        self.n_errors = 0
        self.n_warnings = 0
        self.global_warnings: list[str] = []
        self.llm_in_flight = False
        self.last_seq = -1
        self.n_events = 0
        self._open: str | None = None
        self._batch_keys: list[str] = []
        self._unsolicited = 0
        self.task_text: str | None = None
        #: The task's own question (a benchmark's dataset question, without the prompt around it), when the run
        #: recorded one (``run_started`` ``question``); the plain views show it instead of the full prompt.
        self.question_text: str | None = str(question) if question else None
        #: Points the agent picked (``select.pick``), in order: ``(card key, world xyz)``; drawn as red spheres.
        self.picks: list[tuple[str, list[float]]] = []
        self.ledger: dict[str, Any] = {}
        self.handle_info: dict[str, dict[str, Any]] = {}
        self.poses: list[dict[str, Any]] = []
        self.answer: dict[str, Any] | None = None
        #: Composite first view: ``{"path", "primary", "tiles"}`` once ``o:0`` carried one, else None.
        self.first_view: dict[str, Any] | None = None
        self._composite_path: str | None = None
        #: The task's given object, else None.
        self.given: dict[str, Any] | None = None
        #: The observer pose of a situated run (``{"position", "yaw_deg"}``, plus ``eye`` once a ``view.ego`` result
        #: gave the exact eye point), from ``run.json`` ``config.ego_pose`` (replay) or ``view.ego`` results.
        self.ego: dict[str, Any] | None = dict(ego) if isinstance(ego, dict) and ego.get("position") else None
        #: Render IDs that were never shown to the agent (batch entries' ``not_shown``).
        self.not_shown: set[str] = set()

    # ------------------------------------------------------------------------------------------ helpers
    @property
    def started(self) -> bool:
        """True once ``run_started`` was seen."""
        return self.run_id is not None

    @property
    def finished(self) -> bool:
        """True once ``run_finished`` was seen."""
        return self.outcome is not None

    def card_list(self) -> list[StepCard]:
        """Cards in timeline order."""
        return list(self.cards.values())

    def cards_snapshot(self) -> list[dict[str, Any]]:
        """JSON-able list of every card (live and replay of the same run give equal snapshots)."""
        return [c.to_dict() for c in self.cards.values()]

    def card_for_render(self, render_id: str) -> StepCard | None:
        """The card whose action produced ``render_id``."""
        for c in self.cards.values():
            if render_id in c.renders:
                return c
        return None

    def latest_render(self) -> str | None:
        """The most recent agent render ID (``r:n``), or None. Right after a composite first view it is
        View 1's tile (the agent camera), not the last tile registered."""
        if not self.trail:
            return None
        fv = self.first_view
        if fv is not None and self.trail[-1].render_id in fv["tiles"]:
            return fv["primary"]
        return self.trail[-1].render_id

    def image_path(self, render_id: str, variant: str) -> Path | None:
        """Absolute path of a render variant PNG (None if unknown or no run root). Variant ``composite`` is the
        composite first-view image."""
        if variant == "composite":
            fv = self.first_view
            return None if fv is None or self.run_root is None else self.run_root / fv["path"]
        r = self.renders.get(render_id)
        if r is None or self.run_root is None:
            return None
        rel = (r.get("paths") or {}).get(variant) or (r["record"].get("variants") or {}).get(variant)
        return None if rel is None else self.run_root / rel

    def _card(self, key: str, seq: int) -> StepCard:
        c = self.cards.get(key)
        if c is None:
            c = self.cards[key] = StepCard(key=key, first_seq=seq)
        return c

    def _target(self, ev: Event) -> StepCard | None:
        """The card an event belongs to: by ``action_id``, else the open card, else the initial ``o:0`` card before
        the first observation."""
        if ev.action_id is not None:
            return self.cards.get(ev.action_id)
        if self._open is not None:
            return self.cards.get(self._open)
        if not any(c.observation_id for c in self.cards.values()):
            c = self._card("o:0", ev.seq)
            if c.tool is None:
                c.actor, c.tool, c.status = "script", "initial view", "running"
            return c
        return None

    # ------------------------------------------------------------------------------------------ apply
    def apply(self, ev: Event | dict[str, Any]) -> None:
        """Consume one event (an :class:`Event` or its dict form). Events must arrive in ``seq`` order."""
        if isinstance(ev, dict):
            ev = Event.from_dict(ev)
        if ev.seq <= self.last_seq:
            raise ValueError(f"event seq {ev.seq} after {self.last_seq}: events must arrive in order")
        self.last_seq = ev.seq
        self.n_events += 1
        p = ev.payload
        handler = getattr(self, f"_on_{ev.type.value}", None)
        if handler is not None:
            handler(ev, p)

    def apply_all(self, events: Iterable[Event | dict[str, Any]]) -> "WorkspaceModel":
        """Apply events in order; returns self."""
        for ev in events:
            self.apply(ev)
        return self

    def _on_run_started(self, ev: Event, p: dict[str, Any]) -> None:
        self.run_id = p.get("run_id")
        self.scene_id = p.get("scene_id")
        self.track = p.get("track")
        self.edit = p.get("edit")
        self.scene_rev = int(p.get("scene_rev") or 0)
        if p.get("question"):
            self.question_text = str(p["question"])
        if p.get("task"):
            self.task_text = str(p["task"])
            self.chat.append(ChatEntry("task", self.question_text or str(p["task"]), ev.seq))

    def _on_run_state(self, ev: Event, p: dict[str, Any]) -> None:
        self.state = S(p["to"])

    def _on_llm_request(self, ev: Event, p: dict[str, Any]) -> None:
        self.llm_in_flight = True
        if p.get("requests_left") is not None:
            self.budget.requests_left = int(p["requests_left"])

    def _on_llm_response(self, ev: Event, p: dict[str, Any]) -> None:
        self.llm_in_flight = False
        usage = p.get("usage") or {}
        self.budget.total_tokens += int(usage.get("total_tokens") or 0)
        if p.get("status") not in ("success", None):
            st = p.get("status")
            words = {"cancelled": "was cancelled", "refusal": "was refused by the model",
                     "truncated": "was cut off"}.get(st, f"failed ({st})")
            self.chat.append(ChatEntry("system", f"The model request {words}: {p.get('error') or ''}".strip(" :"),
                                       ev.seq))

    def _on_budget(self, ev: Event, p: dict[str, Any]) -> None:
        b = self.budget
        b.requests_used = int(p.get("requests_used", b.requests_used))
        b.requests_left = p.get("requests_left", b.requests_left)
        b.images_sent = int(p.get("images_sent", b.images_sent))
        b.images_left = p.get("images_left", b.images_left)

    def _on_action_proposed(self, ev: Event, p: dict[str, Any]) -> None:
        if ev.action_id is not None:
            key = ev.action_id
            if key in self.cards:  # a repeated action_id (duplicate or reuse): keep cards distinct
                key = f"{key}#{ev.seq}"
        else:
            key = f"#{ev.seq}"
        c = self._card(key, ev.seq)
        env, text = _parse_raw(p.get("raw"))
        c.actor = p.get("actor")
        c.tool = p.get("tool") or (env or {}).get("tool")
        c.raw = text[:2000]
        if env is not None:
            c.args = env.get("args")
            c.memo = env.get("memo")
        n = p.get("batch_len")
        if isinstance(n, int) and n > 1:  # one card per action of the batch
            c.batch_id, c.batch_index, c.batch_len = p.get("batch_id"), p.get("batch_index"), n
            if c.batch_index == 1:
                self._batch_keys = []
            self._batch_keys.append(key)
        self._open = key

    def _on_action_rejected(self, ev: Event, p: dict[str, Any]) -> None:
        c = self._open_or_target(ev)
        if c is not None:
            c.status = "rejected"
            c.error_code, c.error_message = p.get("code"), p.get("message")
        self.n_errors += 1
        if p.get("stage") == "budget":  # the agent loop rejected it unexecuted: no observation follows
            self._open = None

    def _open_or_target(self, ev: Event) -> StepCard | None:
        if self._open is not None and (ev.action_id is None or self._open.split("#")[0] == ev.action_id):
            return self.cards[self._open]
        return self._target(ev)

    def _on_approval_requested(self, ev: Event, p: dict[str, Any]) -> None:
        self.pending_approval = ApprovalCard(p.get("token", ""), p.get("kind", ""), p.get("summary", ""),
                                             dict(p.get("payload") or {}), p.get("tool"), p.get("action_id"))
        c = self._open_or_target(ev)
        if c is not None:
            c.status = "awaiting_approval"
            c.approval = {"token": p.get("token"), "kind": p.get("kind"), "summary": p.get("summary"),
                          "resolved": None}

    def _on_approval_resolved(self, ev: Event, p: dict[str, Any]) -> None:
        tok = p.get("token")
        if self.pending_approval is not None and self.pending_approval.token == tok:
            self.pending_approval = None
        c = self._open_or_target(ev)
        if c is not None:
            if c.approval is None:
                c.approval = {"token": tok}
            c.approval["resolved"] = {"approved": p.get("approved"), "accepted": p.get("accepted"),
                                      "by": p.get("by"), "reason": p.get("reason")}
            if c.status == "awaiting_approval":
                c.status = "running"
        from pcharness.gui.narrate import approval_resolution_sentence

        self.chat.append(ChatEntry("system", approval_resolution_sentence(tok, p.get("approved"), p.get("accepted"),
                                                                          p.get("by")), ev.seq))

    def _on_action_started(self, ev: Event, p: dict[str, Any]) -> None:
        c = self._open_or_target(ev)
        if c is not None:
            c.status = "running"
            c.tool = p.get("tool", c.tool)
            c.args = p.get("args", c.args)
            c.actor = p.get("actor", c.actor)

    def _on_action_completed(self, ev: Event, p: dict[str, Any]) -> None:
        c = self._open_or_target(ev)
        if c is None:
            return
        if c.status != "rejected":
            c.status = p.get("status", c.status)
        c.error_code = p.get("error_code") or c.error_code
        c.created = list(p.get("created") or [])
        for r in p.get("renders") or []:
            if r not in c.renders:
                c.renders.append(r)
        c.state_changed = bool(p.get("state_changed"))
        c.scene_rev = p.get("scene_rev")
        if p.get("status") == "not_run":
            c.reason = p.get("reason")

    def _on_batch_observation(self, ev: Event, p: dict[str, Any]) -> None:
        """The observation answering a batch: each action's card gets its own entry
        (status, result, error or not-run reason), each image goes to the card whose action rendered it, and the
        chat gets one line that groups the reply."""
        from pcharness.gui.narrate import batch_summary

        entries = list(p.get("batch") or [])
        cards = [self.cards[k] for k in self._batch_keys if k in self.cards][-len(entries):]
        for c, e in zip(cards, entries):
            c.observation_id = p.get("observation_id")
            st = e.get("status")
            if st == "not_run":
                c.status, c.reason = "not_run", e.get("reason") or c.reason
                c.error_code = e.get("code") or c.error_code
            elif st == "error":
                err = e.get("error") or {}
                c.error_code = c.error_code or err.get("code")
                c.error_message = err.get("message")
                if c.status != "rejected":
                    c.status = "error"
            elif c.status in ("running", "proposed"):
                c.status = st
            if e.get("not_shown"):
                c.not_shown = [str(x) for x in e["not_shown"]]
                self.not_shown.update(c.not_shown)
            if e.get("result"):
                c.result = dict(e["result"])
                self._note_pick(c, e["result"])
                self._note_ego(e["result"])
            self._learn_handles(c, {**p, "error": e.get("error")})
            c.scene_rev = p.get("scene_rev", c.scene_rev)
        for im in p.get("images") or []:
            rid = str(im.get("render_id"))
            owner = next((c for c in cards if rid in c.renders), cards[-1] if cards else None)
            if owner is None:
                continue
            path = (self.renders.get(rid, {}).get("paths") or {}).get(im.get("variant"))
            owner.images.append(CardImage(rid, str(im.get("variant")), path, int(im.get("width", 0)),
                                          int(im.get("height", 0))))
        last = next((c for c in reversed(cards) if c.status != "not_run"), cards[-1] if cards else None)
        for w in p.get("warnings") or []:
            code = w.get("code") if isinstance(w, dict) else str(w)
            if last is not None and code not in last.warnings:
                last.warnings.append(code)
        b = p.get("budget") or {}
        if b:
            self.budget.requests_left = b.get("requests_left", self.budget.requests_left)
            self.budget.images_left = b.get("images_left", self.budget.images_left)
            self.budget.must_finalize = bool(b.get("must_finalize"))
        self.chat.append(ChatEntry("system", batch_summary(entries), ev.seq))
        self._open = None
        self._batch_keys = []

    def _note_pick(self, c: "StepCard", result: dict[str, Any]) -> None:
        """Record an agent ``select.pick`` hit (its world ``xyz``) for the red pick markers."""
        xyz = result.get("xyz")
        if c.tool == "select.pick" and isinstance(xyz, list) and len(xyz) == 3:
            self.picks.append((c.key, [float(v) for v in xyz]))

    def _note_ego(self, result: dict[str, Any]) -> None:
        """A ``view.ego`` result names the pose and the exact eye point it used."""
        ego = result.get("ego")
        if not isinstance(ego, dict) or not isinstance(ego.get("pose"), dict):
            return
        pose = ego["pose"]
        cur = dict(self.ego or {})
        cur.update({"position": list(pose.get("position") or cur.get("position") or []),
                    "yaw_deg": pose.get("yaw_deg", cur.get("yaw_deg"))})
        if isinstance(ego.get("eye"), list) and len(ego["eye"]) == 3:
            cur["eye"] = [float(v) for v in ego["eye"]]
        self.ego = cur

    def _on_observation(self, ev: Event, p: dict[str, Any]) -> None:
        if p.get("batch"):
            self._on_batch_observation(ev, p)
            return
        c = self._open_or_target(ev)
        if c is None:
            self._unsolicited += 1
            c = self._card(p.get("observation_id") or f"#{ev.seq}", ev.seq)
            c.actor, c.tool, c.status = "engine", "unsolicited observation", p.get("status", "ok")
        c.observation_id = p.get("observation_id")
        c.result = dict(p.get("result") or {}) or c.result
        self._note_pick(c, p.get("result") or {})
        self._note_ego(p.get("result") or {})
        given = (p.get("result") or {}).get("given")
        if isinstance(given, dict) and given.get("handle"):
            self.given = {k: given.get(k) for k in ("handle", "label", "n_points")}
        self._learn_handles(c, p)
        if c.status in ("running", "proposed"):
            c.status = p.get("status", c.status)
        err = p.get("error")
        if err:
            c.error_code = c.error_code or err.get("code")
            c.error_message = err.get("message")
            if c.status not in ("rejected",):
                c.status = "error"
        c.images = []
        fv = (p.get("result") or {}).get("first_view")
        if self._composite_path is not None and isinstance(fv, dict):  # composite first view
            tiles = [str(t.get("render_id")) for t in fv.get("tiles") or []]
            primary = next((str(t.get("render_id")) for t in fv.get("tiles") or [] if t.get("view") == 1),
                           tiles[0] if tiles else None)
            self.first_view = {"path": self._composite_path, "primary": primary, "tiles": tiles}
            c.images.append(CardImage(primary or "composite", "composite", self._composite_path, 1280, 956))
        self._composite_path = None
        for im in p.get("images") or []:
            rid = str(im.get("render_id"))
            rec = self.renders.get(rid, {})
            path = (rec.get("paths") or {}).get(im.get("variant"))
            c.images.append(CardImage(rid, str(im.get("variant")), path, int(im.get("width", 0)),
                                      int(im.get("height", 0))))
        for w in p.get("warnings") or []:
            code = w.get("code") if isinstance(w, dict) else str(w)
            if code not in c.warnings:
                c.warnings.append(code)
        c.scene_rev = p.get("scene_rev", c.scene_rev)
        b = p.get("budget") or {}
        if b:
            self.budget.requests_left = b.get("requests_left", self.budget.requests_left)
            self.budget.images_left = b.get("images_left", self.budget.images_left)
            self.budget.must_finalize = bool(b.get("must_finalize"))
        if c.tool == "answer.final" and c.status == "ok":
            args = c.args or {}
            text = str(args.get("answer", ""))
            conf = args.get("confidence")
            g = ", ".join(f"{x.get('handle')} ({x.get('role')})" for x in args.get("grounding") or [])
            self.chat.append(ChatEntry("agent", f"{text}\n[confidence {conf}; grounding {g or 'none'}; "
                                                f"limitations: {args.get('limitations', '')}]", ev.seq))
        self._open = None

    def _learn_handles(self, c: StepCard, p: dict[str, Any]) -> None:
        """Update :attr:`handle_info` (names, labels, counts, sources) from an observation's ledger and from
        ``select.save`` / ``answer.final`` results, so sentences and the outcome panel can name objects."""
        led = (p.get("ledger") or {}).get("handles")
        if isinstance(led, dict):
            self.ledger = dict(led)
            for h, e in led.items():
                info = self.handle_info.setdefault(str(h), {})
                info.update({k: e.get(k) for k in ("name", "n_active", "n_total", "valid") if k in e})
        res = c.result or {}
        if c.tool == "select.save" and c.created and not p.get("error"):
            a = c.args or {}
            info = self.handle_info.setdefault(c.created[0], {})
            info.update({"name": a.get("name"), "label": a.get("label"), "source": a.get("source")})
            for k in ("n_active", "n_total"):
                if res.get(k) is not None:
                    info[k] = res[k]
        if c.tool == "answer.final":
            for g in res.get("resolved_grounding") or []:
                if g.get("source"):
                    self.handle_info.setdefault(str(g.get("handle")), {})["source"] = g["source"]

    def _push_pose(self, cam: Any) -> None:
        """Append an agent camera pose (``render`` / ``view_changed``) unless it repeats the last one."""
        if not isinstance(cam, dict) or "eye" not in cam or "target" not in cam:
            return
        if self.poses and self.poses[-1] == cam:
            return
        self.poses.append(dict(cam))

    def _on_render(self, ev: Event, p: dict[str, Any]) -> None:
        rec = p.get("record") or {}
        rid = str(rec.get("render_id"))
        self.renders[rid] = {"record": rec, "paths": dict(p.get("paths") or {}), "shown": list(p.get("shown") or [])}
        c = self._open_or_target(ev)
        key = c.key if c is not None else (ev.action_id or "?")
        if c is not None and rid not in c.renders:
            c.renders.append(rid)
        self.trail.append(TrailEntry(rid, dict(rec.get("camera") or {}), key, int(rec.get("scene_rev", 0))))
        self._push_pose(rec.get("camera"))

    def _on_artifact(self, ev: Event, p: dict[str, Any]) -> None:
        if p.get("kind") == "first_view_composite":  # attached to the next observation (o:0)
            self._composite_path = str(p.get("path"))

    def _on_view_changed(self, ev: Event, p: dict[str, Any]) -> None:
        self.agent_view = dict(p)
        self._push_pose(p.get("camera"))

    def _on_warning(self, ev: Event, p: dict[str, Any]) -> None:
        code = str(p.get("code"))
        self.n_warnings += 1
        c = self._open_or_target(ev)
        if c is not None:
            if code not in c.warnings:
                c.warnings.append(code)
        else:
            from pcharness.gui.narrate import warning_text

            self.global_warnings.append(code)
            self.chat.append(ChatEntry("system", f"Note: {warning_text(code)}.", ev.seq))

    def _on_error(self, ev: Event, p: dict[str, Any]) -> None:
        from pcharness.gui.narrate import error_reason

        self.n_errors += 1
        self.chat.append(ChatEntry("system", f"Engine error: {error_reason(p.get('code'), p.get('message'))}"[:300],
                                   ev.seq))

    def _on_human_input(self, ev: Event, p: dict[str, Any]) -> None:
        if p.get("kind") == "commit":
            cmd = p.get("command") or {}
            self.chat.append(ChatEntry("system", f"You changed the scene ({cmd.get('kind')}).", ev.seq))
            return
        self.chat.append(ChatEntry("human", str(p.get("text", "")), ev.seq, p.get("hint")))

    def _on_command_committed(self, ev: Event, p: dict[str, Any]) -> None:
        self.scene_rev = int(p.get("scene_rev", self.scene_rev))
        self.membership_rev = int(p.get("membership_rev", self.membership_rev))
        self.scene_changes += 1

    def _on_run_finished(self, ev: Event, p: dict[str, Any]) -> None:
        self.outcome = dict(p)
        self.llm_in_flight = False
        self.pending_approval = None
        from pcharness.gui.narrate import outcome_sentence

        self.answer = self._read_answer(p)
        self.chat.append(ChatEntry("system", outcome_sentence(p), ev.seq))

    def _read_answer(self, p: dict[str, Any]) -> dict[str, Any] | None:
        """``artifacts/answer.json`` of a finished run (the engine writes it before ``run_finished``), or None."""
        if p.get("outcome") != "answer" or self.run_root is None:
            return None
        path = self.run_root / str(p.get("answer_path") or "artifacts/answer.json")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    # ------------------------------------------------------------------------------------------ views
    def chat_lines(self, width: int = 64) -> list[str]:
        """Wrapped chat history lines for display."""
        out: list[str] = []
        prefix = {"task": "TASK", "human": "YOU", "agent": "ANSWER", "system": "--"}
        for e in self.chat:
            lines = wrap(e.text, width)
            out.append(f"{prefix.get(e.role, e.role)}: {lines[0]}")
            out += [f"    {x}" for x in lines[1:]]
            if e.hint:
                out.append(f"    (hint: {e.hint.get('n_points')} point(s), view rev "
                           f"{(e.hint.get('view_record') or {}).get('scene_rev')})")
        return out

    def badges(self) -> str:
        """Error/warning badge text."""
        return f"errors {self.n_errors} | warnings {self.n_warnings}"

    def card_lines(self) -> list[str]:
        """Timeline list entries: plain-English sentences (see :meth:`StepCard.line`)."""
        cards = list(self.cards.values())
        return [c.line(self.handle_info, self.finished and i == len(cards) - 1) for i, c in enumerate(cards)]

    def plain_card_lines(self) -> list[str]:
        """Timeline entries of the non-verbose panel: only the plain sentence of each card
        (:func:`pcharness.gui.narrate.plain_card`), no key, badge, image count, handle, JSON or code."""
        from pcharness.gui.narrate import plain_card

        cards = list(self.cards.values())
        return [plain_card(c, self.handle_info, self.finished and i == len(cards) - 1) for i, c in enumerate(cards)]

    def is_last_card(self, key: str) -> bool:
        """True for the newest card (a rejection there ended the run once the run is over)."""
        return bool(self.cards) and next(reversed(self.cards)) == key

    def approval_lines(self) -> list[str]:
        """Plain-language lines of the pending approval card (empty when none)."""
        pa = self.pending_approval
        return pa.lines(self.handle_info) if pa is not None else []


# ------------------------------------------------------------------------------------------------ point size

_GROW_KEYS = frozenset({ord("+"), ord("="), "+", "=", "PLUS", "EQUALS", "KP_ADD", "KP_PLUS"})
_SHRINK_KEYS = frozenset({ord("-"), "-", "MINUS", "KP_SUBTRACT", "KP_MINUS"})


@dataclass
class PointSize:
    """Point size (pixels) of the human viewer's scene cloud, changed from the keyboard like Open3D's default
    visualizer: ``+``, ``=`` and keypad ``+`` grow it by ``step``; ``-`` and keypad ``-`` shrink it; clamped to
    ``[lo, hi]``. Open3D ``KeyName`` values are character codes, and GLFW reports the keypad keys with the same codes.
    It never affects agent renders, which use their own ``RenderRecord.point_size_px``."""

    size: float = 2.0
    step: float = 1.0
    lo: float = 1.0
    hi: float = 10.0

    def handle_key(self, key: Any) -> bool:
        """Apply one key press (an int key code, a ``KeyName``, a one-character string or a key name). Returns True
        for a point-size key (the caller consumes it), also when the size is already at the clamp."""
        k = getattr(key, "value", key)
        if isinstance(k, str) and len(k) > 1:
            k = k.upper()
        if k in _GROW_KEYS:
            self.size = min(self.hi, self.size + self.step)
            return True
        if k in _SHRINK_KEYS:
            self.size = max(self.lo, self.size - self.step)
            return True
        return False


# ------------------------------------------------------------------------------------------------ agent view

@dataclass
class AgentViewMode:
    """The "Agent view" toggle: ``on``, ``submode`` (``exact`` | ``locked``), ``variant``
    (``clean`` | ``marked``) and the ``selected`` render (None = the latest). ``saved_human_camera`` is whatever
    the front-end stores to restore the human camera exactly when the mode is left (opaque here).

    **Follow latest**: ``follow`` is ON by default. While it is ON, the
    timeline selection (:meth:`shown_card`) is the newest card and the agent view shows the newest render, so both
    jump to every new step. Picking any other card (:meth:`select_step`, also via a trail glyph or a thumbnail) turns
    it OFF and pins that step (``card``, and ``selected`` = its render). :meth:`set_follow` (True) turns it back ON and
    jumps to the newest step."""

    on: bool = False
    submode: str = "exact"
    variant: str = "clean"
    selected: str | None = None
    saved_human_camera: Any = None
    follow: bool = True
    card: str | None = None

    def select_step(self, model: WorkspaceModel, card_key: str, render_id: str | None = None) -> bool:
        """The user picked timeline card ``card_key`` (``render_id``: a specific render of it, e.g. a thumbnail;
        default its last render). Picking the newest card while following changes nothing; any other pick turns
        ``follow`` OFF and pins the card and render (a card without a render keeps the render shown now). Returns
        the new ``follow``."""
        card = model.cards.get(card_key)
        if card is None:
            return self.follow
        newest = next(reversed(model.cards))
        rid = render_id if render_id is not None else (card.renders[-1] if card.renders else None)
        if self.follow and card_key == newest and rid in (None, model.latest_render()):
            return True
        shown = self.selected or model.latest_render()
        self.follow = False
        self.card = card_key
        self.selected = rid if rid is not None else shown
        return False

    def set_follow(self, on: bool) -> None:
        """Turn "Follow latest" on (unpins: jump to the newest step) or off (pins the step shown now)."""
        self.follow = bool(on)
        if self.follow:
            self.selected = None
            self.card = None

    def pin_current(self, model: WorkspaceModel) -> None:
        """Turn follow OFF, pinning the step and render shown now (the user unticked "Follow latest")."""
        if self.follow:
            self.card = self.shown_card(model)
            self.selected = self.selected or model.latest_render()
        self.follow = False

    def shown_card(self, model: WorkspaceModel) -> str | None:
        """Key of the timeline card to highlight: the newest while following (or when the pinned card no longer
        exists, e.g. after scrubbing a replay back), else the pinned one."""
        if not model.cards:
            return None
        if self.follow or self.card not in model.cards:
            return next(reversed(model.cards))
        return self.card

    def enter(self, human_camera: Any, submode: str | None = None) -> None:
        """Turn the mode on, remembering ``human_camera`` (only when entering from off)."""
        if submode is not None:
            if submode not in ("exact", "locked"):
                raise ValueError(f"submode must be exact or locked, got {submode!r}")
            self.submode = submode
        if not self.on:
            self.saved_human_camera = human_camera
        self.on = True

    def leave(self) -> Any:
        """Turn the mode off and return the saved human camera (to restore it exactly)."""
        cam, self.saved_human_camera = self.saved_human_camera, None
        self.on = False
        return cam

    def target(self, model: WorkspaceModel) -> dict[str, Any] | None:
        """What the viewer shows: ``{render_id, record, image_path, variant, banner, stale}`` for the selected (or
        latest) render, or None when there is no render. ``variant`` falls back to the first of ``clean``,
        ``highlight``, ``after``, ``before`` that the render has (inspect/show renders have only ``highlight``).
        ``stale`` is True when the render's ``scene_rev`` differs from the model's."""
        rid = self.selected if (self.selected in model.renders) else model.latest_render()
        if rid is None or rid not in model.renders:
            return None
        rec = model.renders[rid]["record"]
        paths = model.renders[rid].get("paths") or {}
        image_variants = [v for v in paths if v not in ("ids", "depth")]
        variant = self.variant if self.variant in image_variants else next(
            (v for v in ("clean", "highlight", "after", "before") if v in image_variants),
            image_variants[0] if image_variants else "clean")
        k = int(rec.get("scene_rev", 0))
        stale = k != model.scene_rev
        banner = f"AGENT VIEW {rid} (scene_rev {k})"
        if rid in model.not_shown:
            banner += "  NOT SHOWN TO THE AGENT (over the reply's image budget)"
        if stale:
            banner += (f"  -- scene is now at scene_rev {model.scene_rev}: the exact image is what the agent saw; "
                       f"locked 3D shows current geometry")
        return {"render_id": rid, "record": rec, "image_path": model.image_path(rid, variant), "variant": variant,
                "banner": banner, "stale": stale, "submode": self.submode}


# ------------------------------------------------------------------------------------------------ panel modes

#: Sections of the workspace panel, top to bottom. ``verbose_toggle``: the checkbox itself;
#: ``task``: the task question; ``task_info``: task id / scene / track / edits; ``outcome``: banner and answer text;
#: ``outcome_details``: confidence, limitations, grounding rows with handles; ``ground_truth``: the "Show ground
#: truth" toggle, the GT text and the verdict; ``run_info``: run title and state line; ``budget``: requests/images
#: left; ``controls``: Run, Step, Pause, Resume, Cancel; ``approval``: the plain approval card with Approve/Deny;
#: ``approval_raw``: its raw-request expander; ``settings``: track, edit, effort; ``new_run``: the New run button;
#: ``ask_edits``: "Ask me before edits"; ``viz_flags``: glyph/frustum/crop/path/trail/highlight; ``agent_view``: the
#: Agent view button; ``agent_view_options``: exact/locked and clean/marked; ``follow``: "Follow latest";
#: ``timeline``: the step list; ``card_detail``: the selected step's sentence; ``card_raw``: its tool, args,
#: result JSON, memo, warnings; ``thumbnails``; ``chat``: the chat history; ``hint``: the Ctrl+click hint line;
#: ``message``: the chat input; ``manual``: the manual action box; ``playback``: step back / forward and the step
#: slider; ``status``: the status line.
PANEL_SECTIONS: tuple[str, ...] = (
    "verbose_toggle", "task", "task_info", "outcome", "outcome_details", "ground_truth", "run_info", "budget",
    "controls", "approval", "approval_raw", "settings", "new_run", "ask_edits", "viz_flags", "agent_view",
    "agent_view_options", "follow", "timeline", "card_detail", "card_raw", "thumbnails", "chat", "hint", "message",
    "manual", "playback", "status")
#: Sections kept when "Verbose" is OFF: the task question, ground truth, the controls, the plain step history and
#: the selected step's plain sentence, the final answer, the chat input and the playback bar. The plain approval
#: card stays too, since a run waiting for approval could not go on without its Approve/Deny buttons.
PLAIN_SECTIONS: frozenset[str] = frozenset({
    "verbose_toggle", "task", "outcome", "ground_truth", "controls", "approval", "new_run", "agent_view", "follow",
    "timeline", "card_detail", "message", "playback"})


def header_lines(question: str | None, task: str | None, verbose: bool, width: int = 40,
                 notes: Sequence[str] = ()) -> list[str]:
    """The run header's lines (the large task text at the top of the panel). Plain view: the task's own dataset
    question when the run recorded one (``QUESTION: ...``), else the task. Verbose: the full task prompt. Never cut:
    a multiple-choice question keeps every option on its own line (the panel scrolls). ``notes``: lines
    that must stay visible in both views (a scene warning, the Mask3D note), each wrapped and prefixed as given."""
    if question and question.strip() and not verbose:
        lines = wrap(f"QUESTION: {question.strip()}", width)
    else:
        q = (task or "").strip() or "(no task yet: type it in the message box below, then click Run)"
        lines = wrap(f"TASK: {q}", width)
    for n in notes:
        if n:
            lines += wrap(str(n), width)
    return lines


def panel_sections(verbose: bool) -> dict[str, bool]:
    """``{section: shown}`` for every :data:`PANEL_SECTIONS` entry: all of them when ``verbose``, else only
    :data:`PLAIN_SECTIONS`. (A section can still be hidden for its own reason, e.g. no approval pending.)"""
    return {name: bool(verbose) or name in PLAIN_SECTIONS for name in PANEL_SECTIONS}


def replay_selections(events: Sequence[Any]) -> list[tuple[str, str, np.ndarray]]:
    """``[(handle, name, point IDs int64)]`` of the selections and objects that exist after ``events`` (a replay
    prefix), from ``command_committed`` payloads: ``selection.create`` adds, ``selection.delete`` removes,
    ``selection.rename`` / ``object.label`` rename, ``undo`` reverts the previous commit. Display only."""
    table: dict[str, tuple[str, np.ndarray]] = {}
    history: list[dict[str, tuple[str, np.ndarray]]] = []
    for ev in events:
        t = ev.type.value if hasattr(ev, "type") else ev.get("type")
        if t != "command_committed":
            continue
        pl = ev.payload if hasattr(ev, "payload") else ev.get("payload", {})
        cmd = (pl or {}).get("command") or {}
        kind, cp = cmd.get("kind"), cmd.get("payload") or {}
        if kind == "undo":
            if history:
                table = history.pop()
            continue
        history.append(dict(table))
        if kind == "selection.create":
            for h in ((pl.get("result") or {}).get("created") or []):
                table[str(h)] = (str(cp.get("name", "")), np.asarray(cp.get("ids", []), dtype=np.int64))
        elif kind == "selection.delete" and str(cp.get("handle")) in table:
            del table[str(cp.get("handle"))]
        elif kind in ("selection.rename", "object.label") and str(cp.get("handle")) in table:
            name = cp.get("name") or cp.get("new_name") or table[str(cp["handle"])][0]
            table[str(cp["handle"])] = (str(name), table[str(cp["handle"])][1])

    def order(h: str) -> tuple[int, int]:
        kind, _, n = h.partition(":")
        return (0 if kind == "sel" else 1, int(n) if n.isdigit() else 0)
    return [(h, table[h][0], table[h][1]) for h in sorted(table, key=order)]


# ------------------------------------------------------------------------------------------------ replay

class ReplayModel:
    """Playback of a run directory: reads ``events.jsonl`` through
    :class:`pcharness.runtime.RunReader` and never executes anything. :meth:`scrub` rebuilds the workspace at any
    event position, so the timeline, agent camera and trail can be scrubbed."""

    def __init__(self, run_dir: str | Path) -> None:
        from pcharness.runtime import RunReader

        self.reader = RunReader(Path(run_dir).resolve())  # absolute: the GT bridge runs in another directory
        self.root = self.reader.root
        self.events = list(self.reader.events())
        self.position = len(self.events)
        self.model = self._fresh().apply_all(self.events)

    def _fresh(self) -> WorkspaceModel:
        """An empty workspace seeded with what ``run.json`` recorded (question, observer pose)."""
        cfg = self.manifest.get("config") or {}
        return WorkspaceModel(self.root, question=cfg.get("question") or None, ego=cfg.get("ego_pose"))

    @property
    def manifest(self) -> dict[str, Any]:
        """``run.json``."""
        return self.reader.manifest

    def scrub(self, position: int) -> WorkspaceModel:
        """The workspace after the first ``position`` events (clamped to ``[0, n]``)."""
        position = max(0, min(int(position), len(self.events)))
        if position < self.position:
            self.model = self._fresh()
            start = 0
        else:
            start = self.position
        self.model.apply_all(self.events[start:position])
        self.position = position
        return self.model

    def steps(self) -> list[int]:
        """Event positions of the playback steps: 0 (before anything), just after each card's observation,
        and the end of the run (where the outcome appears). Step ``k`` shows the workspace after ``steps()[k]``
        events."""
        if getattr(self, "_steps", None) is None:
            self._steps = sorted({0, *(p for _, p in self.card_positions()), len(self.events)})
        return list(self._steps)

    @property
    def step_index(self) -> int:
        """Index of the step shown (the last step at or before :attr:`position`)."""
        st = self.steps()
        return max(i for i, p in enumerate(st) if p <= self.position)

    def goto_step(self, k: int) -> WorkspaceModel:
        """Show step ``k`` (clamped to the step range), backward or forward; display only, never executes."""
        st = self.steps()
        return self.scrub(st[max(0, min(int(k), len(st) - 1))])

    def card_positions(self) -> list[tuple[str, int]]:
        """``(card key, event position just after that card's observation)`` for scrubbing card by card."""
        if getattr(self, "_card_positions", None) is not None:
            return list(self._card_positions)
        out: list[tuple[str, int]] = []
        m = WorkspaceModel(self.root)
        for i, ev in enumerate(self.events, 1):
            before = m._open
            m.apply(ev)
            if ev.type == T.OBSERVATION:
                key = before or (ev.payload.get("observation_id") if ev.payload else None) or "?"
                if before is None and "o:0" in m.cards and not out:
                    key = "o:0"
                out.append((key, i))
        self._card_positions = out
        return list(out)


__all__ = ["PANEL_SECTIONS", "PLAIN_SECTIONS", "header_lines", "panel_sections", "replay_selections", "ASCII_MAP", "AgentViewMode", "ApprovalCard", "BudgetMeter", "CardImage", "ChatEntry", "ControlState",
           "PointSize", "ReplayModel", "StepCard", "TrailEntry", "WorkspaceModel", "controls_for", "ascii_text",
           "fit_line", "wrap"]
