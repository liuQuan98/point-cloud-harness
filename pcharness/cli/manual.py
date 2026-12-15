"""``pch manual``: a REPL that feeds ``pch/1`` actions to the engine, one per line.

Input lines (stdin or ``--actions FILE.jsonl``):

- a JSON object with ``"protocol"``: a complete envelope, passed to the engine verbatim;
- a JSON object without ``"protocol"`` (e.g. ``{"tool":"view.preset","args":{"preset":"top"}}``), or the
  shorthand ``TOOL {ARGS}`` (e.g. ``select.pick {"render_id":"r:1","pixel":[320,240]}``): completed with
  ``protocol``, a fresh ``action_id`` (``m:n``) and the latest ``observation_id``;
- a JSON string (``"..."``): its decoded text is passed verbatim (raw or fenced texts, protocol tests);
- a meta-command: ``:ledger :renders :undo :approve :deny :say TEXT :obs :help :quit``;
- empty lines and lines starting with ``#`` are ignored.

Every action goes through ``Engine.execute`` (the same path as the agent) with ``actor="human"``; a stale
``observation_id`` only gives a warning event.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import IO, Any, Iterator

from pcharness.cli.approvals import TerminalApprovals, approval_policy
from pcharness.cli.printer import EventPrinter
from pcharness.cli.session import EXIT_ERROR, build_engine, exit_code

HELP = """meta-commands:
  :ledger           print the compact ledger (handles, counts, boxes, memos)
  :renders          list renders and their files
  :undo             undo the last command as a human commit (no approval asked)
  :approve | :deny  decide the next (or the pending) approval request
  :say TEXT         queue human_input text for the agent
  :obs              print the latest observation JSON
  :help             this text
  :quit             end the session (the run ends FINISHED/no_answer unless answered)
actions: a pch/1 JSON envelope, an object {"tool":..,"args":..}, or `TOOL {ARGS}` shorthand."""

_SHORTHAND = re.compile(r"^([a-z_]+\.[a-z_]+)\s*(\{.*\})?\s*$")


class ManualSession:
    """Drives one engine from lines of text. ``out`` receives observation JSON (``print_obs``); ``err`` receives
    meta-command output, so ``out`` holds only event lines and observations (``pch replay`` reproduces it)."""

    def __init__(self, engine: Any, approvals: TerminalApprovals, out: IO[str], *, print_obs: bool = False,
                 err: IO[str] | None = None) -> None:
        self.engine = engine
        self.approvals = approvals
        self.out = out
        self.err = err if err is not None else sys.stderr
        self.print_obs = print_obs
        self.n = 0
        self.last_obs: Any = None
        self.quit = False

    def say(self, text: str) -> None:
        self.err.write(text + "\n")
        self.err.flush()

    def start(self, task: str = "") -> Any:
        """Issue ``o:0``."""
        self.last_obs = self.engine.initial_observation(task)
        self._show(self.last_obs)
        return self.last_obs

    def _show(self, obs: Any) -> None:
        if self.print_obs:
            self.out.write(json.dumps(obs.to_dict(), separators=(",", ":"), ensure_ascii=False) + "\n")
            self.out.flush()

    def action_text(self, line: str) -> str | dict | None:
        """Turn an input line into what ``Engine.execute`` takes (None if the line is not an action)."""
        s = line.strip()
        if s.startswith('"'):
            try:
                v = json.loads(s)
            except ValueError:
                return s
            return v if isinstance(v, str) else s
        if s.startswith("{"):
            try:
                d = json.loads(s)
            except ValueError:
                return s  # the engine reports INVALID_JSON
            if isinstance(d, dict) and "protocol" not in d and "tool" in d:
                return self._complete(d)
            return s
        m = _SHORTHAND.match(s)
        if m:
            try:
                args = json.loads(m.group(2)) if m.group(2) else {}
            except ValueError as e:
                self.say(f"pch: could not parse args: {e}")
                return None
            return self._complete({"tool": m.group(1), "args": args})
        return s

    def _complete(self, d: dict) -> dict:
        self.n += 1
        out = {"protocol": "pch/1", "action_id": f"m:{self.n}",
               "observation_id": str(self.engine.latest_observation)}
        out.update(d)
        out.setdefault("args", {})
        return out

    def handle(self, line: str) -> None:
        """Process one input line."""
        s = line.strip()
        if not s or s.startswith("#"):
            return
        if s.startswith(":"):
            self.meta(s)
            return
        act = self.action_text(s)
        if act is None:
            return
        self.last_obs = self.engine.execute(act, actor="human")
        self._show(self.last_obs)

    def meta(self, s: str) -> None:
        cmd, _, rest = s.partition(" ")
        eng = self.engine
        if cmd in (":quit", ":q", ":exit"):
            self.quit = True
        elif cmd == ":help":
            self.say(HELP)
        elif cmd == ":ledger":
            self.say(json.dumps(eng.ledger.to_dict(), separators=(",", ":")))
        elif cmd == ":renders":
            for h, e in sorted(eng.renders.items()):
                rec = e.record
                files = " ".join(f"{k}={v}" for k, v in sorted(e.paths.items()))
                self.say(f"{h} rev={rec.scene_rev} {rec.camera.projection} {files}")
            if not eng.renders:
                self.say("(no renders)")
        elif cmd == ":undo":
            res = eng.commit_human("undo", {})
            err = f" {res.error.code.value}: {res.error.message}" if res.error is not None else ""
            self.say(f"undo: {'ok' if res.ok else 'failed'} rev={eng.store.state.rev}{err}")
        elif cmd in (":approve", ":deny"):
            self.approvals.queue_decision(cmd == ":approve")
        elif cmd == ":say":
            if rest.strip():
                eng.inject_human(rest.strip())
        elif cmd == ":obs":
            if self.last_obs is not None:
                self.say(json.dumps(self.last_obs.to_dict(), indent=1, ensure_ascii=False))
        else:
            self.say(f"pch: unknown meta-command {cmd} (:help lists them)")

    @property
    def run_over(self) -> bool:
        return self.engine.state.value in ("FINISHED", "CANCELLED", "FAILED")


def _lines(path: str | None, interactive: bool) -> Iterator[str]:
    if path is not None:
        with open(path, encoding="utf-8") as f:
            yield from f
        return
    if interactive:
        while True:
            try:
                yield input("pch> ")
            except EOFError:
                return
    else:
        yield from sys.stdin


def run_manual(args: Any) -> int:
    """Entry point of ``pch manual`` (parsed ``args``). Returns the exit code."""
    interactive = args.actions is None and sys.stdin.isatty()
    err = sys.stderr
    policy = approval_policy(interactive, args.approve_all)
    try:
        session = build_engine(args.scene, track=args.track, edit=args.edit, run_dir=args.run_dir,
                               run_prefix="manual", approval_policy=policy, voxel_m=args.voxel,
                               stale_observation="warn", repeated_failure_ends_run=False,
                               config={"mode": "manual"},
                               notice=lambda m: print(m, file=err))
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(f"pch manual: {e}", file=err)
        return EXIT_ERROR
    eng = session.engine
    eng.bus.subscribe(EventPrinter(sys.stdout, verbose=args.verbose, json_mode=args.json), lossless=True)
    approvals = TerminalApprovals(eng, ask=input if interactive else None,
                                  say=lambda m: print(f"pch: {m}", file=err))
    eng.bus.subscribe(approvals, lossless=True)
    print(f"pch manual: run dir {session.run_dir}", file=err)
    ms = ManualSession(eng, approvals, sys.stdout, print_obs=args.obs, err=err)
    try:
        ms.start(args.task or "")
        for line in _lines(args.actions, interactive):
            if ms.run_over:
                print("pch manual: the run has ended; remaining input ignored", file=err)
                break
            ms.handle(line)
            if ms.quit:
                break
    except KeyboardInterrupt:
        print("\npch manual: interrupted", file=err)
    finally:
        if not ms.run_over:
            eng.finish("no_answer", "manual session ended")
        eng.close()
    finish_run_dir(session.run_dir, sheet=not args.no_sheet, out=err)
    return exit_code(eng.outcome)


def finish_run_dir(run_dir: Path, *, sheet: bool, out: IO[str]) -> None:
    """Write ``contact_sheet.png`` into the run dir (when there are images) and print where things are."""
    if not sheet:
        return
    from pcharness.cli.replay import write_contact_sheet
    from pcharness.runtime import RunReader

    path = write_contact_sheet(RunReader(run_dir), Path(run_dir) / "contact_sheet.png")
    if path is not None:
        print(f"pch: contact sheet {path}", file=out)
