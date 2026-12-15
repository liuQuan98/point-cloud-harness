"""GUI session controller: builds the engine and agent, runs them on a worker thread, and forwards engine events to
the view-model on the GUI main thread.

No Open3D import. Threading model:

- The GUI main thread owns the :class:`~pcharness.gui.viewmodel.WorkspaceModel`. Engine events are delivered by a
  lossless bus subscriber that only *posts* ``model.apply(event)`` to the main thread (``post`` is
  ``gui.Application.instance.post_to_main_thread`` in the app; :class:`MainThreadQueue` in tests), so the GUI sees
  every event in ``seq`` order and never blocks the engine.
- Agent and engine work (model requests, tools, renders) runs on one worker thread, one job at a time (Run, Step,
  a manual action). Pause, resume, cancel, approve/deny and chat input are called from the main thread; they are
  thread-safe in the engine and never wait on the worker (cancel waits on a helper thread).

Engine placement: in-process. The agent renders with CPU z-buffer backend, which creates no Open3D/Filament
engine, so it cannot conflict with ``gui.Application``. The view-model is fed purely by
event dicts, so the subprocess message API (``EngineClient``; ``{"op": "events", "since": n}``) can feed it
unchanged if an in-process engine ever proves unstable (:func:`poll_remote_events`).

API calls: only a live ``--llm`` route makes any, through ``make_llm`` -> ``LLMClient.from_config`` with a
per-run budget; ``mock:FILE`` and ``replay:RUN_DIR`` never touch the network.
"""

from __future__ import annotations

import io
import queue
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from pcharness.contracts import Event, RunState
from pcharness.gui.hints import PendingHint, StaleHintError, bind_hint
from pcharness.gui.viewmodel import ControlState, WorkspaceModel, controls_for
from pcharness.runtime.batch import FRONT_END_MAX_BATCH

S = RunState

#: Default mock-LLM "thinking" delay in the GUI, seconds (so a human can watch and interrupt a request).
DEFAULT_MOCK_DELAY_S = 1.0
#: Approval wait in the GUI before the action fails with APPROVAL_REQUIRED, seconds.
DEFAULT_APPROVAL_TIMEOUT_S = 900.0


class MainThreadQueue:
    """A ``post(fn)`` target for tests and headless use: callables queue up and run when :meth:`pump` is called
    (on the thread that plays "main thread")."""

    def __init__(self) -> None:
        self._q: queue.SimpleQueue = queue.SimpleQueue()

    def __call__(self, fn: Callable[[], Any]) -> None:
        self._q.put(fn)

    def pump(self) -> int:
        """Run every queued callable in order; returns how many ran."""
        n = 0
        while True:
            try:
                fn = self._q.get_nowait()
            except queue.Empty:
                return n
            fn()
            n += 1


@dataclass(frozen=True)
class GuiConfig:
    """Session settings. ``track``/``edit``/``effort`` are fixed when a run starts (the GUI disables them after).

    ``llm``: ``mock:FILE`` | ``replay:RUN_DIR`` | a live route (``ROUTE`` or ``ROUTE:MODEL``) | None (manual mode
    only).
    ``mock_delay_s``: simulated request latency of the mock (interruptible). ``run_dir``: run directory of the
    first run (later runs get fresh ones under ``outputs/runs/``). ``max_batch``: actions per model reply in agent
    runs."""

    scene: str
    llm: str | None = None
    track: str = "T1"
    edit: bool = False
    effort: str = "medium"
    task: str = ""
    max_requests: int = 10
    max_images: int | None = None   # no harness image limit
    voxel_m: float | None = None
    run_dir: str | None = None
    mock_delay_s: float = DEFAULT_MOCK_DELAY_S
    approval_timeout_s: float = DEFAULT_APPROVAL_TIMEOUT_S
    keep_images: int = 3
    task_id: str | None = None
    initial_views: tuple[dict[str, Any], ...] | None = None
    ask_before_edits: bool = True
    max_batch: int = FRONT_END_MAX_BATCH
    #: ``o:0`` image: None = the front-end default ``composite_a`` (a replayed LLM keeps the
    #: recorded run's own first view; :func:`pcharness.cli.session.resolve_first_view`).
    first_view: str | None = None


class GuiApproval:
    """Approval policy of a GUI session: with ``ask_first`` (the "Ask me before edits" checkbox, default on) every
    destructive command waits for Approve/Deny (like ``AskHuman``); with it off, edits are approved at once
    and the engine logs ``approval_resolved`` with ``by`` = ``GuiAutoApprove`` (the card then says auto-approved).
    The flag may change at any time from the GUI main thread; ``decide`` reads it on the worker thread."""

    def __init__(self, timeout_s: float = DEFAULT_APPROVAL_TIMEOUT_S, ask_first: bool = True) -> None:
        self.timeout_s = float(timeout_s)
        self.ask_first = bool(ask_first)

    @property
    def name(self) -> str:
        """Policy name for ``run.json`` and ``approval_resolved.by``."""
        return "GuiAskHuman" if self.ask_first else "GuiAutoApprove"

    def decide(self, request: Any) -> bool | None:
        """None (ask the human) when asking first, else True (auto-approve)."""
        return None if self.ask_first else True


def make_gui_llm(spec: str, *, max_requests: int, max_images: int | None, mock_delay_s: float = 0.0) -> Any:
    """The LLM for a GUI session. ``mock:FILE`` is ``ScriptPolicy`` behind a ``MockLLM`` whose every reply
    takes ``mock_delay_s`` seconds (cancellable in flight); other specs go to ``make_llm``."""
    from pcharness.agent.backends import ScriptPolicy, make_llm, run_budget

    if spec.startswith("mock:") and mock_delay_s > 0:
        from pcharness.llm import MockLLM, MockReply

        pol = ScriptPolicy.from_file(spec[5:])

        def fn(messages: list[Any]) -> Any:
            text = pol(messages)
            return None if text is None else MockReply(text=text, delay_s=mock_delay_s)
        return MockLLM(fn, budget=run_budget(max_requests, max_images), max_attempts=1)
    return make_llm(spec, max_requests=max_requests, max_images=max_images)


def default_engine_factory(cfg: GuiConfig, mode: str, approval_policy: Any, run_dir: str | None) -> Any:
    """Build an engine for ``cfg.scene`` with the CLI's builder (real store + CPU renderer + tools, or the
    fakes for ``fake``). Agent runs use ``stale_observation="error"``, manual runs ``"warn"`` (as ``pch manual``)."""
    from pcharness.cli.session import build_engine, resolve_first_view

    sess = build_engine(cfg.scene, track=cfg.track, edit=cfg.edit, run_dir=run_dir, run_prefix=f"gui-{mode}",
                        first_view=resolve_first_view(cfg.first_view, cfg.llm if mode == "agent" else None),
                        approval_policy=approval_policy, voxel_m=cfg.voxel_m,
                        stale_observation="error" if mode == "agent" else "warn",
                        repeated_failure_ends_run=mode == "agent",
                        max_batch=cfg.max_batch if mode == "agent" else 1,
                        config={"mode": f"gui-{mode}", "front_end": "pch gui", "llm": cfg.llm, "task_id": cfg.task_id,
                                "reasoning_effort": cfg.effort, "max_requests": cfg.max_requests,
                                "max_images": cfg.max_images})
    return sess.engine


class SessionController:
    """One GUI session: at most one run at a time (``new_run`` starts the next).

    ``post``: schedules a callable on the GUI main thread. ``engine_factory(cfg, mode, approval_policy, run_dir)``
    and ``llm_factory(cfg)`` are injectable for tests. ``on_change()`` (optional) is posted after every model
    update and busy-state change so the front-end can refresh.
    """

    def __init__(self, cfg: GuiConfig, post: Callable[[Callable[[], Any]], None], *,
                 engine_factory: Callable[..., Any] | None = None,
                 llm_factory: Callable[[GuiConfig], Any] | None = None,
                 on_change: Callable[[], Any] | None = None) -> None:
        self.cfg = cfg
        self.post = post
        self.engine_factory = engine_factory or default_engine_factory
        self.llm_factory = llm_factory or (lambda c: make_gui_llm(c.llm, max_requests=c.max_requests,
                                                                   max_images=c.max_images,
                                                                   mock_delay_s=c.mock_delay_s))
        self.on_change = on_change
        self.model = WorkspaceModel()
        self.engine: Any = None
        self.agent: Any = None
        self.mode: str | None = None
        self.busy = False
        self.notices: list[str] = []
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self._worker: threading.Thread | None = None
        self._worker_lock = threading.Lock()
        self._pending_messages: list[tuple[str, Any]] = []
        self._manual: Any = None
        self._first_run_dir = cfg.run_dir
        self._closed = False
        self.errors: list[str] = []
        self.approval_policy = GuiApproval(cfg.approval_timeout_s, cfg.ask_before_edits)

    def set_ask_before_edits(self, on: bool) -> None:
        """The "Ask me before edits" checkbox: may change at any time, also mid-run (applies to the next edit)."""
        self.approval_policy.ask_first = bool(on)
        self.cfg = replace(self.cfg, ask_before_edits=bool(on))

    # ------------------------------------------------------------------------------------------ settings
    @property
    def has_llm(self) -> bool:
        """True when an LLM backend is configured (Run/Step available)."""
        return bool(self.cfg.llm)

    def configure(self, **changes: Any) -> None:
        """Change ``track``/``edit``/``effort``/``task``/budgets before a run starts (ValueError afterwards)."""
        if self.engine is not None:
            raise ValueError("settings are fixed once a run has started; use New run")
        self.cfg = replace(self.cfg, **changes)

    def controls(self) -> ControlState:
        """Control state for the displayed run state (call on the main thread)."""
        return controls_for(self.model.state if self.engine is not None else None, busy=self.busy,
                            pending_approval=self.model.pending_approval is not None, has_llm=self.has_llm,
                            mode=self.mode)

    def notice(self, text: str) -> None:
        """Record a front-end notice (shown in the status line)."""
        self.notices.append(text)
        self._changed()

    def _changed(self) -> None:
        if self.on_change is not None:
            self.post(self.on_change)

    # ------------------------------------------------------------------------------------------ engine / agent
    def _ensure_engine(self, mode: str) -> Any:
        if self.engine is not None:
            if self.mode != mode:
                raise RuntimeError(f"this run is driven in {self.mode} mode; start a New run for {mode} mode")
            return self.engine
        run_dir, self._first_run_dir = self._first_run_dir, None
        self.approval_policy.timeout_s = float(self.cfg.approval_timeout_s)
        eng = self.engine_factory(self.cfg, mode, self.approval_policy, run_dir)
        model = self.model
        self.model.run_root = Path(eng.run_dir)

        def forward(ev: Event) -> None:
            self.post(lambda ev=ev: self._apply(model, ev))
        eng.bus.subscribe(forward, lossless=True)
        self.engine, self.mode = eng, mode
        for text, hint in self._pending_messages:
            try:
                eng.inject_human(text, hint)
            except ValueError as e:  # a hint made stale before the run started
                self.notice(f"queued message not sent: {e}")
        self._pending_messages = []
        if mode == "agent":
            from pcharness.agent import Agent, ImageRetention, PromptConfig

            llm = self.llm_factory(self.cfg)
            self.agent = Agent(eng, llm, PromptConfig(reasoning_effort=self.cfg.effort),
                               ImageRetention(keep_last=self.cfg.keep_images))
        return eng

    def _apply(self, model: WorkspaceModel, ev: Event) -> None:
        if model is self.model:
            model.apply(ev)
            if self.on_change is not None:
                self.on_change()

    def live_notice(self) -> str | None:
        """The announcement for a live route (printed before the first call), or None for offline backends."""
        from pcharness.agent import is_live

        if not self.cfg.llm or not is_live(self.cfg.llm):
            return None
        return (f"LIVE model {self.cfg.llm}: at most {self.cfg.max_requests} API calls (retries included) and "
                f"{'unlimited' if self.cfg.max_images is None else self.cfg.max_images} images; reasoning_effort {self.cfg.effort}")

    # ------------------------------------------------------------------------------------------ worker
    def _submit(self, name: str, fn: Callable[[], Any]) -> bool:
        if self._closed:
            return False
        if self.busy:
            self.notice(f"{name}: busy (wait for the current step, or pause/cancel)")
            return False
        self.busy = True
        self._changed()
        self._jobs.put((name, fn))
        with self._worker_lock:
            if self._worker is None:
                self._worker = threading.Thread(target=self._work, name="pch-gui-worker", daemon=True)
                self._worker.start()
        return True

    def _work(self) -> None:
        while not self._closed:
            try:
                name, fn = self._jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                fn()
            except Exception as e:  # noqa: BLE001  (report; end the run as FAILED if it is still live)
                self.errors.append(f"{name}: {e!r}")
                self.notice(f"{name} failed: {e!r}")
                eng = self.engine
                if eng is not None and eng.state.value not in ("FINISHED", "CANCELLED", "FAILED", "IDLE"):
                    try:
                        eng.fail(f"gui {name} crashed: {e!r}")
                    except Exception:  # noqa: BLE001
                        pass
            finally:
                self.busy = False
                self._changed()

    def wait_idle(self, timeout: float = 60.0) -> bool:
        """Block until no job is running (tests and shutdown). Returns False on timeout."""
        deadline = time.monotonic() + timeout
        while self.busy or not self._jobs.empty():
            if time.monotonic() > deadline:
                return False
            time.sleep(0.01)
        return True

    # ------------------------------------------------------------------------------------------ controls
    def _start_agent(self) -> None:
        eng = self._ensure_engine("agent")
        if not self.agent._started:
            kw = {} if self.cfg.initial_views is None else {"initial_views": list(self.cfg.initial_views)}
            self.agent.start(self.cfg.task, self.cfg.max_requests, max_images=self.cfg.max_images, **kw)

    def run(self) -> bool:
        """Run (or continue) the agent until the run ends; pause/cancel interrupt it."""
        if not self.has_llm:
            self.notice("no --llm configured: Run needs an LLM (manual mode works without)")
            return False

        def job() -> None:
            self._start_agent()
            if self.engine.state == S.PAUSED:
                self.agent.resume()
            while self.agent.step():
                pass
            if not self.agent.done and self.engine.state == S.RUNNING:
                self.engine.finish("no_answer", "agent loop ended")
        return self._submit("run", job)

    def step(self) -> bool:
        """One agent step: one model request -> one action -> one observation (the first Step also issues ``o:0``
        and the initial views). From PAUSED: resume, step once, pause again."""
        if not self.has_llm:
            self.notice("no --llm configured: Step needs an LLM")
            return False

        def job() -> None:
            self._start_agent()
            was_paused = self.engine.state == S.PAUSED
            if was_paused:
                self.agent.resume()
            self.agent.step()
            if was_paused and self.engine.state == S.RUNNING:
                self.engine.request_pause()
        return self._submit("step", job)

    def pause(self) -> None:
        """Pause: takes effect between actions (an in-flight request completes, its action is held)."""
        eng = self.engine
        if eng is None:
            return
        try:
            eng.request_pause()
        except Exception as e:  # noqa: BLE001  (IllegalTransition: nothing to pause)
            self.notice(f"pause: {e}")

    def resume(self) -> None:
        """Resume a paused run (or withdraw a pending pause)."""
        if self.agent is not None:
            self.agent.resume()
        elif self.engine is not None:
            try:
                self.engine.resume()
            except Exception as e:  # noqa: BLE001
                self.notice(f"resume: {e}")

    def cancel(self) -> None:
        """Cancel the run, including an in-flight model request (its late reply is discarded). Never blocks the
        caller: the agent's cancel (which may wait for the request to unwind) runs on a helper thread."""
        if self.agent is not None:
            threading.Thread(target=self.agent.cancel, name="pch-gui-cancel", daemon=True).start()
        elif self.engine is not None:
            self.engine.request_cancel()

    def decide(self, approve: bool) -> bool:
        """Approve or deny the pending destructive command (token from the approval card). Returns whether the
        engine accepted the decision (a token voided by a commit is refused)."""
        card = self.model.pending_approval
        eng = self.engine
        if eng is None:
            return False
        token = card.token if card is not None else (eng.pending_approvals or [None])[0]
        if token is None:
            self.notice("no pending approval")
            return False
        return bool(eng.resolve_approval(token, approve))

    def send(self, text: str, hint: PendingHint | None = None, state: Any = None) -> str | None:
        """Queue a chat message (with an optional pending hint) for the next observation via
        ``engine.inject_human``. A hint made before a geometry edit is rejected (:class:`StaleHintError`): the
        message is not sent and the error text is returned. ``state``: the scene state the hint is checked against
        when no engine exists yet (the displayed store). Returns None on success."""
        text = text.strip()
        if not text and hint is None:
            return "empty message"
        bound = None
        if hint is not None:
            st = self.engine.store.state if self.engine is not None else state
            try:
                bound = bind_hint(hint, st)
            except StaleHintError as e:
                self.notice(str(e))
                return str(e)
        msg = text or "(hint)"
        if self.engine is None:
            self._pending_messages.append((msg, bound))
            self.notice("message queued for o:0")
            return None
        try:
            if self.agent is not None:
                self.agent.inject_human(msg, bound)
            else:
                self.engine.inject_human(msg, bound)
        except ValueError as e:  # the engine rejects a hint that went stale after our check
            self.notice(str(e))
            return str(e)
        return None

    def manual(self, line: str) -> bool:
        """Execute one manual action line (envelope, ``{"tool","args"}`` or ``TOOL {ARGS}`` shorthand) through the
        same engine path as ``pch manual`` (``Engine.execute(..., actor="human")``)."""
        def job() -> None:
            eng = self._ensure_engine("manual")
            if self._manual is None:
                from pcharness.cli.manual import ManualSession

                self._manual = ManualSession(eng, _NoApprovals(), io.StringIO(), err=io.StringIO())
                self._manual.start(self.cfg.task)
            act = self._manual.action_text(line)
            if act is not None:
                eng.execute(act, actor="human")
        return self._submit("manual", job)

    def end_manual(self) -> None:
        """End a manual run (FINISHED / no_answer unless it was answered)."""
        eng = self.engine
        if eng is not None and self.mode == "manual" and eng.state.value in ("RUNNING", "PAUSED"):
            eng.finish("no_answer", "manual session ended")

    def new_run(self) -> bool:
        """Close the current run (cancelling it if live) and reset to a fresh, unstarted session."""
        if self.busy:
            self.notice("new run: cancel or wait for the current step first")
            return False
        self.close_run()
        self.model = WorkspaceModel()
        self.engine = self.agent = self._manual = None
        self.mode = None
        self._changed()
        return True

    def close_run(self) -> None:
        """End and close the current engine (transcript flushed)."""
        eng = self.engine
        if eng is None:
            return
        if eng.state.value in ("RUNNING", "PAUSED", "PAUSE_REQUESTED", "WAITING_FOR_APPROVAL"):
            if self.agent is not None:
                self.agent.cancel(wait_s=2.0)
            else:
                eng.request_cancel()
        self.wait_idle(10.0)
        try:
            eng.close()
        except Exception:  # noqa: BLE001
            pass

    def close(self, timeout: float = 5.0) -> bool:
        """Shut down: cancel a live run, stop the worker, close the engine, and join the worker thread (at most
        ``timeout`` seconds; it polls its job queue every 0.2 s). Returns True when the worker has stopped (or never
        started)."""
        self.close_run()
        self._closed = True
        with self._worker_lock:
            w = self._worker
        if w is None or w is threading.current_thread():
            return True
        w.join(timeout)
        return not w.is_alive()


class _NoApprovals:
    """Approval stub for the GUI's ManualSession (the approval card resolves through the engine directly)."""

    def queue_decision(self, approve: bool) -> None:  # pragma: no cover
        pass


def poll_remote_events(client: Any, model: WorkspaceModel) -> int:
    """Subprocess fallback: fetch new events from an :class:`~pcharness.runtime.EngineClient` (message API op
    ``events``) and apply them to ``model``. Returns how many were applied."""
    resp = client.request({"op": "events", "since": model.last_seq + 1})
    if not resp.get("ok"):
        raise RuntimeError(f"engine error: {resp.get('error')}")
    evs = resp["events"]
    for d in evs:
        model.apply(Event.from_dict(d))
    return len(evs)


__all__ = ["DEFAULT_APPROVAL_TIMEOUT_S", "DEFAULT_MOCK_DELAY_S", "GuiApproval", "GuiConfig", "MainThreadQueue", "SessionController",
           "default_engine_factory", "make_gui_llm", "poll_remote_events"]
