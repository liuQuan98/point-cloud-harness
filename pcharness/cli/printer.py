"""Event printer: one compact line per event.

The printer is a pure function of the event sequence (it keeps only what earlier events said, e.g. which tool an
action ran and where each render was written), so ``pch replay`` reproduces the live printout exactly. Timestamps
are never printed. ``verbose=False`` hides the low-information types in :data:`QUIET_TYPES`; ``json_mode`` prints
each raw event as one JSON line instead.

Example line::

    [o:4] select.save ok created sel:2 (n=1840) | renders r:5 -> renders/r0005_marked.png
"""

from __future__ import annotations

import json
from typing import IO, Any, Callable

from pcharness.contracts import Event, EventType

E = EventType

#: Types shown only with ``verbose`` (the observation line already summarises them).
QUIET_TYPES = frozenset({E.RUN_STATE, E.ACTION_STARTED, E.ACTION_COMPLETED, E.RENDER, E.VIEW_CHANGED, E.ARTIFACT})

ARG_CHARS = 140


def _short(obj: Any, n: int = ARG_CHARS) -> str:
    s = obj if isinstance(obj, str) else json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 3] + "..."


def _tool_args(raw: Any) -> tuple[str | None, Any]:
    """Best-effort ``(tool, args)`` from an ``action_proposed`` raw action (dict or text)."""
    d = raw
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("```") and "{" in s and "}" in s:  # one fenced object (display only; never repaired)
            s = s[s.index("{"):s.rindex("}") + 1]
        try:
            d = json.loads(s)
        except ValueError:
            return None, None
    if isinstance(d, dict):
        return d.get("tool"), d.get("args")
    return None, None


class EventPrinter:
    """Format events as compact lines. Call :meth:`format` per event (returns None for hidden events), or use
    the instance as a lossless bus subscriber that writes to ``out``."""

    def __init__(self, out: IO[str] | Callable[[str], Any] | None = None, *, verbose: bool = False,
                 json_mode: bool = False) -> None:
        self.verbose = verbose
        self.json_mode = json_mode
        self._write = (out.write if hasattr(out, "write") else out) if out is not None else None
        self._out = out
        self._tool: dict[str, str] = {}
        self._paths: dict[str, dict[str, str]] = {}

    def __call__(self, ev: Event) -> None:
        line = self.format(ev)
        if line is not None and self._write is not None:
            self._write(line + "\n")
            flush = getattr(self._out, "flush", None)
            if flush is not None:
                flush()

    def format(self, ev: Event) -> str | None:
        """One line for ``ev`` (no trailing newline), or None if hidden at this verbosity."""
        self._learn(ev)
        if self.json_mode:
            return json.dumps(ev.to_dict(), separators=(",", ":"), ensure_ascii=False)
        if ev.type in QUIET_TYPES and not self.verbose:
            return None
        fn = getattr(self, "_f_" + ev.type.value, None)
        body = fn(ev, ev.payload) if fn is not None else _short(ev.payload)
        return body

    # -- state
    def _learn(self, ev: Event) -> None:
        p = ev.payload
        if ev.type == E.ACTION_PROPOSED and ev.action_id:
            tool = p.get("tool") or _tool_args(p.get("raw"))[0]
            if tool:
                self._tool[ev.action_id] = tool
        elif ev.type == E.RENDER:
            rid = (p.get("record") or {}).get("render_id")
            if rid:
                self._paths[str(rid)] = dict(p.get("paths") or {})

    def _aid(self, ev: Event) -> str:
        return f"[{ev.action_id}]" if ev.action_id else "[-]"

    # -- formatters (one per event type)
    def _f_run_started(self, ev: Event, p: dict) -> str:
        line = (f"[run] {p.get('run_id')} started scene={p.get('scene_id')} rev={p.get('scene_rev')} "
                f"track={p.get('track')} edit={'yes' if p.get('edit') else 'no'} "
                f"tools={','.join(p.get('tools_enabled') or [])}" + (f" task={_short(p['task'], 80)!s}"
                                                                     if p.get("task") else ""))
        if p.get("question"):   # the dataset's own question (benchmarks), in full: options must not be cut
            line += " question=" + " | ".join(x.strip() for x in str(p["question"]).splitlines() if x.strip())
        return line

    def _f_run_state(self, ev: Event, p: dict) -> str:
        return f"[state] {p.get('from')} -> {p.get('to')}"

    def _f_llm_request(self, ev: Event, p: dict) -> str:
        bits = " ".join(f"{k}={p[k]}" for k in ("purpose", "n_messages", "images", "requests_left") if k in p)
        return f"[llm] request {bits}".rstrip()

    def _f_llm_response(self, ev: Event, p: dict) -> str:
        usage = p.get("usage") or {}
        tok = usage.get("total_tokens")
        text = p.get("text")
        tail = f" {_short(text, 100)}" if text else (f" error={p.get('error')}" if p.get("error") else "")
        return (f"[llm] {p.get('status')} tokens={tok} attempts={p.get('attempts')}"
                f"{' cached' if p.get('cached') else ''}{tail}")

    def _f_action_proposed(self, ev: Event, p: dict) -> str:
        tool, args = _tool_args(p.get("raw"))
        tool = p.get("tool") or tool
        actor = p.get("actor")
        if tool is None:
            return f"{self._aid(ev)} > ({actor}) {_short(p.get('raw'), 100)}"
        n = p.get("batch_len")
        batch = f"[{p.get('batch_id')} {p.get('batch_index')}/{n}] " if isinstance(n, int) and n > 1 else ""
        return f"{self._aid(ev)} > {batch}{tool} {_short(args if args is not None else {})}"

    def _f_action_rejected(self, ev: Event, p: dict) -> str:
        return f"{self._aid(ev)} x rejected ({p.get('stage')}) {p.get('code')}: {_short(p.get('message', ''), 160)}"

    def _f_approval_requested(self, ev: Event, p: dict) -> str:
        return f"{self._aid(ev)} ? approval {p.get('token')} {p.get('kind')}: {p.get('summary') or _short(p.get('payload'))}"

    def _f_approval_resolved(self, ev: Event, p: dict) -> str:
        verdict = "approved" if p.get("approved") else "denied"
        acc = "" if p.get("accepted", True) else " (not applied" + (f": {p['reason']}" if p.get("reason") else "") + ")"
        return f"{self._aid(ev)} = {p.get('token')} {verdict} by {p.get('by')}{acc}"

    def _f_action_started(self, ev: Event, p: dict) -> str:
        return f"{self._aid(ev)} started {p.get('tool')} ({p.get('actor')})"

    def _f_action_completed(self, ev: Event, p: dict) -> str:
        code = f" {p['error_code']}" if p.get("error_code") else ""
        if p.get("status") == "not_run":
            return f"{self._aid(ev)} not run {p.get('tool')}{code}: {_short(p.get('reason', ''), 120)}"
        return (f"{self._aid(ev)} completed {p.get('tool')} {p.get('status')}{code} rev={p.get('scene_rev')} "
                f"commits={len(p.get('commits') or [])}")

    def _f_observation(self, ev: Event, p: dict) -> str:
        batch = p.get("batch")
        if batch:  # one observation answers the whole reply
            tool = f"batch of {len(batch)} [" + ", ".join(
                f"{e.get('action_id')} {e.get('tool')} {e.get('status')}"
                + (f" {(e.get('error') or {}).get('code')}" if e.get("status") == "error" else "")
                for e in batch) + "]"
        elif p.get("observation_id") == "o:0":
            tool = "initial"
        elif ev.action_id is None:
            tool = "(unparsed action)" if p.get("status") == "error" else "unsolicited"
        else:
            tool = self._tool.get(ev.action_id, "?")
        parts = [f"[{p.get('observation_id')}] {tool} {p.get('status')}"]
        err = p.get("error")
        if err:
            parts.append(f"{err.get('code')}: {_short(err.get('message', ''), 160)}")
        created = p.get("created") or []
        if created:
            handles = (p.get("ledger") or {}).get("handles") or {}
            result = p.get("result") or {}
            shown = []
            for h in created:
                n = (handles.get(h) or {}).get("n_active")
                if n is None and len(created) == 1:
                    n = result.get("n_active", result.get("n"))
                shown.append(f"{h} (n={n})" if n is not None else h)
            parts.append("created " + ", ".join(shown))
        if p.get("state_changed"):
            parts.append(f"rev={p.get('scene_rev')}")
        for w in p.get("warnings") or []:
            parts.append(f"warn {w.get('code')}")
        mk = (p.get("result") or {}).get("markers") if isinstance(p.get("result"), dict) else None
        if mk:  # where each requested marker landed
            parts.append("markers " + ", ".join(
                f"{m.get('id')} " + ("off-screen" if m.get("pixel") is None else
                                     f"{m.get('pixel')}{' occluded' if m.get('occluded') else ''}")
                for m in mk if isinstance(m, dict)))
        line = " ".join(parts)
        imgs = p.get("images") or []
        if imgs:
            rs = []
            for im in imgs:
                rid, var = str(im.get("render_id")), im.get("variant")
                path = self._paths.get(rid, {}).get(var)
                rs.append(f"{rid} -> {path}" if path else f"{rid} ({var})")
            line += " | renders " + ", ".join(rs)
        return line

    def _f_render(self, ev: Event, p: dict) -> str:
        rec = p.get("record") or {}
        paths = p.get("paths") or {}
        imgs = ", ".join(f"{k}={v}" for k, v in paths.items() if v.endswith(".png"))
        return f"{self._aid(ev)} render {rec.get('render_id')} rev={rec.get('scene_rev')} {imgs}"

    def _f_view_changed(self, ev: Event, p: dict) -> str:
        cam = p.get("camera") or {}
        return (f"{self._aid(ev)} view {cam.get('projection')} eye={_short(cam.get('eye'), 60)} "
                f"crop={'yes' if p.get('crop') else 'no'} ps={p.get('proposal_set')}")

    def _f_artifact(self, ev: Event, p: dict) -> str:
        return f"{self._aid(ev)} artifact {p.get('kind')} {p.get('path')}"

    def _f_warning(self, ev: Event, p: dict) -> str:
        return f"{self._aid(ev)} ! {p.get('code')}: {_short(p.get('message', ''), 160)}"

    def _f_error(self, ev: Event, p: dict) -> str:
        return f"{self._aid(ev)} !! {p.get('code')}: {_short(p.get('message', ''), 200)}"

    def _f_human_input(self, ev: Event, p: dict) -> str:
        if p.get("kind") == "commit":
            cmd = p.get("command") or {}
            res = p.get("result") or {}
            return f"[human] commit {cmd.get('kind')} {'ok' if res.get('ok') else 'failed'}"
        return f"[human] {_short(p.get('text', ''), 160)}"

    def _f_budget(self, ev: Event, p: dict) -> str:
        return f"[budget] {_short(p)}"

    def _f_command_committed(self, ev: Event, p: dict) -> str:
        cmd = p.get("command") or {}
        res = p.get("result") or {}
        created = res.get("created") or []
        extra = f" created {','.join(created)}" if created else ""
        return (f"{self._aid(ev)} commit {cmd.get('kind')} by {p.get('actor')}{extra} -> rev={p.get('scene_rev')} "
                f"membership_rev={p.get('membership_rev')}")

    def _f_run_finished(self, ev: Event, p: dict) -> str:
        reason = f" ({p['reason']})" if p.get("reason") else ""
        return f"[run] finished {p.get('state')} outcome={p.get('outcome')}{reason}"
