"""The sequential, resumable episode loop of the benchmark runner (:mod:`pcharness.eval.bench.run`).

A front end (:class:`BatchFrontend`) turns its items into episodes; :func:`episode_loop` runs them one after the
other into an experiment directory (:mod:`.expio`) with the shared safety machinery:

- **Resume:** run keys with a final row in ``results.jsonl`` (``done``, ``skipped``, ``task_error``) are skipped
  (:func:`pending`); infrastructure rows (``api_failure``, ``cancelled``, ``incomplete``, ``tool_timeout``,
  ``budget_refused``) re-run by default; ``--retry-failed`` also re-runs ``failed`` outcomes (runner exceptions) and
  ``task_error`` rows. A run dir left by an unfinished attempt is first renamed to ``<run_key>.incomplete-<k>``
  (smallest free ``k >= 1``; the engine refuses a used run dir). A truncated last line of ``results.jsonl`` (crash
  mid-write) is moved to ``results.jsonl.corrupt-<ts>`` before the next append.
- **Ctrl-C** stops the batch: the interrupted item writes no row (it re-runs on resume), everything else is flushed,
  exit code 130.
- **Patient mode** (default): a request whose attempt fails for an uncontrolled reason (transport error or timeout,
  HTTP 429, 5xx, an HTTP 200 body with ``error``, without ``choices`` or not JSON, a transient HTTP 400 per the
  route's ``transient_400_markers``, and the account states ``out_of_credit``: HTTP 401/402/403 or a body naming
  quota / credit / balance / billing / insufficient funds) is retried in the same episode and conversation until it
  succeeds: the item is not failed, not re-run, and its request count is unchanged. Backoff 30 s, 1, 2, 5, 10,
  30 min, then every 30 min (``retry-after`` honoured up to 30 min); account states probe every 30 min. While
  waiting, ``<exp_dir>/WAITING.json`` holds ``{reason, kind, since, attempts, next_probe, item, ...}`` and every probe
  logs a line starting ``PCH_WAIT`` (:meth:`pcharness.llm.WaitPolicy.wait_line`); the file goes when the wait ends.
  Attempts without a completion are not charged to ``--confirm-calls`` (ledger ``infra_attempt``) and are counted in
  rows, ``run.json`` config and ``experiment.json`` (``infra_attempts``, ``wait_s``). Waits are off the per-run wall
  budget and the tool watchdog. The batch stops (exit code 3, resumable, no row for the current item) when the
  invocation's total wait exceeds ``--max-wait-h`` or the server rejects one request with another 4xx 3 times (a
  harness problem). ``--no-patient`` restores bounded retries.
- **Outage breaker:** after 3 consecutive items end in ``api_failure`` the batch stops (exit code 3, resumable).
- **Tool watchdog:** a single tool action running longer than ``--tool-timeout-s`` (default 300) gives the item the
  infrastructure status ``tool_timeout`` and stops the batch (exit code 3); the stuck thread cannot be killed, so the
  process should be restarted (rerun the same command).
- **Call gate and cap:** the worst-case number of model requests over the pending episodes is printed; a live route
  needs ``--confirm-calls N`` or nothing starts and no client is built. N is a hard cap of this invocation and may be
  below the worst case: before each item the loop checks that the calls left under the cap cover that item's request
  ceiling (patient mode: failed attempts are not charged; with ``--no-patient`` ``max_requests x max_attempts``, since
  transport retries are charged to the cap and the ledger but not to the item's ``max_requests``) and otherwise stops
  cleanly (exit code 3, summary of done / remaining / calls used). ``experiment.json`` keeps ``calls_charged_total``
  across invocations. Live calls go through ``pcharness.agent.backends.make_llm`` -> ``pcharness.llm`` (budgets,
  ledger) with **one client per batch**. A session/day budget refusal (episode outcome ``budget_refused``) stops the
  batch (row status ``budget_refused``, not final): rerun the same command to resume.
- **Provenance and locks:** each ``run.json`` config records ``harness`` (``git_head``, ``dirty``, ``contracts``) and
  ``prompt_sha256`` (the system prompt text; ``experiment.json`` lists the distinct values). Front ends refuse to
  resume an experiment whose locked fields changed (:func:`locked_mismatch`).

Exit codes: 0 done, 1 usage error, 2 call gate refused, 3 stopped resumably (budget refusal, cap below the next
item's worst case, outage breaker, tool timeout, patient-mode wait ceiling, a request the server keeps rejecting),
130 interrupted (Ctrl-C).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from pcharness.eval.bench.expio import append_result, latest_rows, needs_rerun
from pcharness.llm.base import DEFAULT_MAX_WAIT_H, WAIT_LOG_PREFIX

#: Names under an output root that are not experiments.
RESERVED_EXP = ("agent", "private", "pytest")
#: Attempts per request of the live client (``pcharness.llm.BaseLLM`` default ``max_attempts``).
LIVE_MAX_ATTEMPTS = 3
#: Marks a locked field that an older experiment.json may lack: absent there, it is not compared.
UNCHECKED = object()


def call_estimate(items: list[Any], budget: Callable[[Any], tuple[int, int | None]]) -> int:
    """Worst-case model requests: the sum of ``budget(item)[0]`` (the front end's per-item request ceiling).
    Transport retries are not counted in an item's request budget; with ``--no-patient`` the worst case is this times
    ``max_attempts``."""
    return sum(int(budget(i)[0]) for i in items)



def is_live(spec: str) -> bool:
    """True for a live route (not ``mock:``/``replay:``)."""
    from pcharness.agent.backends import is_live as _live

    return _live(spec)



def load_ref(ref: dict[str, Any], scene_cache: dict[str, Any]) -> Any:
    """The dataset scene of a ``scene_ref`` (one-entry cache: the batch runs task by task)."""
    from pcharness.data import load_scene

    key = json.dumps(ref, sort_keys=True)
    if key not in scene_cache:
        scene_cache.clear()
        scene_cache[key] = load_scene(ref["adapter"], ref["scene_id"], **dict(ref.get("load_opts") or {}))
    return scene_cache[key]



def incomplete_dir(rd: Path) -> Path:
    """``<rd>.incomplete-<k>`` with the smallest ``k >= 1`` that does not exist yet."""
    k = 1
    while rd.with_name(f"{rd.name}.incomplete-{k}").exists():
        k += 1
    return rd.with_name(f"{rd.name}.incomplete-{k}")


def pending(items: list[Any], exp_dir: Path, retry_failed: bool) -> list[Any]:
    """Items that resume runs (:func:`pcharness.eval.bench.expio.needs_rerun`): no row, a non-final infra row
    (``api_failure``, ``cancelled``, ``incomplete``, ``tool_timeout``, ``budget_refused``) or an old ``done`` row
    with outcome ``cancelled`` / an LLM api failure; ``--retry-failed`` adds ``failed`` outcomes (runner exceptions)
    and ``task_error`` rows."""
    rows = latest_rows(exp_dir)
    return [it for it in items if needs_rerun(rows.get(it.key), retry_failed)]



@dataclass
class Episode:
    """What a front end hands :func:`episode_loop` for one item: the engine (run dir, scene, tools, ``run.json``
    config), the agent-visible task text, the episode budget, the initial views (passed to ``Agent.run`` as is) and
    extra prompt option flags (``PromptConfig.options``)."""

    engine: Any
    prompt: str
    max_requests: int
    max_images: int | None
    initial_views: Any = None
    prompt_options: tuple[str, ...] = ()
    hard_max_requests: int | None = None   # hidden ceiling of a soft request cap


class BatchFrontend:
    """Hooks :func:`episode_loop` calls; one subclass per front end. Items need a ``key``: the run key, which is
    also the run dir relative to the experiment dir."""

    #: Exceptions from :meth:`build` that mark the item ``skipped`` (no episode, no call), and the reason prefix.
    skip_errors: tuple[type[BaseException], ...] = ()
    skip_reason: str = "skipped"
    #: Exceptions from :meth:`build` that are deterministic task-construction errors (bad item, missing scene
    #: file): the item gets a final ``task_error`` row (no episode, no call; ``--retry-failed`` re-runs it).
    task_errors: tuple[type[BaseException], ...] = ()

    def budget(self, item: Any) -> tuple[int, int | None]:
        """``(max_requests, max_images)`` of the item's episode (``max_images`` None: no image cap)."""
        raise NotImplementedError

    def hard_max_requests(self, item: Any) -> int:
        """The hidden request ceiling of the item's episode; the default is the model-visible ``max_requests`` (a
        hard cap)."""
        return int(self.budget(item)[0])

    def row_fields(self, item: Any) -> dict[str, Any]:
        """Front-end fields of the item's ``results.jsonl`` row."""
        return {}

    def run_id(self, exp: str, item: Any) -> str:
        return f"{exp}.{item.key}.{uuid.uuid4().hex[:6]}"

    def config(self, item: Any, run_id: str, max_requests: int, max_images: int) -> dict[str, Any]:
        """The ``run.json`` config of the item's episode."""
        raise NotImplementedError

    def build(self, item: Any, run_dir: Path, run_id: str, config: dict[str, Any]) -> Episode:
        """The episode (engine created in ``run_dir``)."""
        raise NotImplementedError

    def offline_llm(self, item: Any, max_requests: int, max_images: int) -> Any:
        """The per-episode offline backend (``mock:`` / ``replay:``)."""
        raise NotImplementedError

    def finish(self, item: Any, row: dict[str, Any], run_dir: Path) -> None:
        """Add fields to the row after the episode (engine closed), before it is appended."""


def locked_mismatch(old: dict[str, Any], want: dict[str, Any], locked: tuple[str, ...],
                    defaults: dict[str, Any] | None = None) -> list[str]:
    """Locked experiment fields whose value in an existing ``experiment.json`` differs from ``want`` (a field the
    old file lacks takes its ``defaults`` value; :data:`UNCHECKED` skips it)."""
    d = defaults or {}
    if not old:
        return []
    return [k for k in locked if not (k not in old and d.get(k) is UNCHECKED) and _old_value(old, k, d) != want.get(k)]


def _old_value(old: dict[str, Any], k: str, d: dict[str, Any]) -> Any:
    """A locked field's recorded value; absent, its default (a callable default is computed from the old file)."""
    if k in old:
        return old[k]
    v = d.get(k)
    return v(old) if callable(v) else v


def locked_diff_text(old: dict[str, Any], want: dict[str, Any], fields: list[str],
                     defaults: dict[str, Any] | None = None) -> str:
    """``field: recorded -> requested`` for each mismatching locked field (the refusal message)."""
    d = defaults or {}
    return "; ".join(f"{k}: {_old_value(old, k, d)!r} -> {want.get(k)!r}" for k in fields)


def budget_gate(exp: str, llm: str, budget_profile: str | None, est: int,
                log: Callable[[str], None] = print, approved_calls: int | None = None) -> int | None:
    """``--budget-profile`` (live routes only, scoped to its experiment prefix) and the per-session note. Returns
    the exit code to stop with (1 usage, 2 refused), or None."""
    live = is_live(llm)
    if budget_profile is not None:
        if not live:
            log("--budget-profile applies to live routes only")
            return 1
        try:
            from pcharness.agent.backends import apply_budget_profile
            from pcharness.llm import load_route

            apply_budget_profile(load_route(llm)[1], budget_profile, exp)
        except (ValueError, KeyError) as e:
            log(f"refusing: {e}")
            return 2
        log(f"budget profile {budget_profile}: raised session/day limits for experiment {exp}")
    if live and approved_calls is not None:
        log(f"approved experiment budget: {approved_calls} calls (hard cap for this invocation; the chat session/day "
            f"limits do not apply)")
        return None
    if live:
        try:
            from pcharness.agent.backends import apply_budget_profile
            from pcharness.llm import load_route

            _, bcfg = load_route(llm)
            if budget_profile is not None:
                bcfg = apply_budget_profile(bcfg, budget_profile, exp)
            sess = int((bcfg or {}).get("max_calls_per_session", 200))
            day = int((bcfg or {}).get("max_calls_per_day", 400))
            if est > sess:
                log(f"note: the estimate exceeds the per-session limit ({sess}); the batch stops when it is reached "
                    f"and the same command resumes it in a new session (daily limit {day})")
        except Exception:  # noqa: BLE001  (the note is advisory)
            pass
    return None


def retry_note(est: int, patient: bool) -> str:
    """The call-estimate line about transport retries: uncharged in patient mode, charged up to
    ``LIVE_MAX_ATTEMPTS`` per request with ``--no-patient``."""
    if patient:
        return (f"  patient mode: failed attempts (outages, out of credit) are retried in place and not charged, so "
                f"the worst case stays {est}")
    return f"  with transport retries (x{LIVE_MAX_ATTEMPTS} attempts per request) at most {est * LIVE_MAX_ATTEMPTS}"


def confirm_gate(llm: str, confirm_calls: int | None, est: int, log: Callable[[str], None] = print) -> int | None:
    """A live route needs ``--confirm-calls N`` (N >= 1): returns 2 (refused) or None. N may be below the worst case
    ``est``: N is then a true hard cap, and the batch stops cleanly (exit code 3,
    resumable) before the first item whose worst case (its hard request ceiling; with ``--no-patient`` times
    ``max_attempts``) no longer fits."""
    if is_live(llm) and (confirm_calls is None or confirm_calls < 1):
        log(f"refusing to start a live batch: pass --confirm-calls N, the approved call cap for this invocation "
            f"(worst case {est}; a smaller N stops cleanly when the next item no longer fits; got {confirm_calls})")
        return 2
    if is_live(llm) and confirm_calls < est:
        log(f"note: --confirm-calls {confirm_calls} is below the worst case {est}: the batch stops cleanly (exit 3, "
            f"resumable) before the first item whose worst case no longer fits under the cap")
    return None


#: Consecutive items ending in ``api_failure`` that stop the batch (resumable exit code 3).
API_FAILURE_BREAKER = 3
#: Default watchdog: a single tool action running longer than this stops the batch (``tool_timeout``).
DEFAULT_TOOL_TIMEOUT_S = 300.0
#: Exit code of a batch interrupted by Ctrl-C (the interrupted item writes no row and re-runs on resume).
EXIT_INTERRUPTED = 130


def _run_agent(agent: Any, ep: Episode, tool_timeout_s: float | None,
               waiting: Callable[[], bool] | None = None) -> tuple[Any, str | None, str | None]:
    """Run one episode on a worker thread while this thread watches it. Returns ``(outcome, stop, detail)``:
    ``stop`` is None (normal end), ``"interrupted"`` (Ctrl-C here, or a KeyboardInterrupt raised inside the episode,
    e.g. in a tool: the agent is cancelled) or ``"tool_timeout"`` (one tool action ran longer than
    ``tool_timeout_s``; ``detail`` names the tool). A stuck tool thread cannot be killed: it is left running (a
    daemon thread, gone when the process exits). ``waiting()`` True (a patient-mode outage wait) pauses the
    watchdog clock."""
    import threading

    from pcharness.contracts import EventType

    eng = agent.engine
    running: dict[str, Any] = {"t": None, "tool": None}
    interrupted = threading.Event()

    def watch(ev: Any) -> None:
        if ev.type == EventType.ACTION_STARTED:
            running["tool"] = ev.payload.get("tool")
            running["t"] = time.monotonic()
        elif ev.type in (EventType.ACTION_COMPLETED, EventType.ACTION_REJECTED):
            running["t"] = None

    def on_interrupt(_agent: Any) -> bool:
        interrupted.set()
        return True

    unsub = eng.bus.subscribe(watch, lossless=True)
    box: dict[str, Any] = {}

    def work() -> None:
        try:
            box["out"] = agent.run(ep.prompt, ep.max_requests, max_images=ep.max_images,
                                   initial_views=ep.initial_views, on_interrupt=on_interrupt,
                                   hard_max_requests=ep.hard_max_requests)
        except BaseException as e:  # noqa: BLE001  (re-raised on the watching thread)
            box["exc"] = e

    th = threading.Thread(target=work, name="pch-episode", daemon=True)
    th.start()
    try:
        while th.is_alive():
            th.join(0.05)
            t0 = running["t"]
            if t0 is not None and waiting is not None and waiting():
                running["t"] = time.monotonic()   # waiting out an outage is not tool time
                continue
            if tool_timeout_s and t0 is not None and th.is_alive() and time.monotonic() - t0 > tool_timeout_s:
                return None, "tool_timeout", str(running["tool"])
    except KeyboardInterrupt:
        interrupted.set()
        agent.cancel()
        th.join(30.0)  # a second Ctrl-C propagates
        return box.get("out"), "interrupted", None
    finally:
        unsub()
    if "exc" in box:
        if isinstance(box["exc"], KeyboardInterrupt):
            return None, "interrupted", None
        raise box["exc"]
    return box["out"], ("interrupted" if interrupted.is_set() else None), None


def _session_calls(model: Any) -> int:
    """Attempts charged so far by ``model``'s session (this invocation) in its ledger."""
    try:
        with model.ledger.transaction() as led:
            return int(led.counts.session.get(model.session_id, 0))
    except Exception:  # noqa: BLE001
        return 0


def episode_loop(exp: str, exp_dir: Path, todo: list[Any], fe: BatchFrontend, *, llm: str,
                 budget_profile: str | None = None, reasoning_effort: str = "medium",
                 max_completion_tokens: int = 16000, keep_images: int = 3, log: Callable[[str], None] = print,
                 llm_factory: Callable[..., Any] | None = None, approved_calls: int | None = None,
                 tool_timeout_s: float | None = DEFAULT_TOOL_TIMEOUT_S, patient: bool = True,
                 max_wait_h: float = DEFAULT_MAX_WAIT_H, waiting_name: str | None = None) -> int:
    """Run ``todo`` sequentially into ``exp_dir`` (module docstring): one client per batch on a live route, the
    pre-item cap check, unfinished run dirs renamed, infra failures recorded, the outage breaker, the tool watchdog,
    patient mode. Appends one ``results.jsonl`` row per item (none for an item interrupted by Ctrl-C or stopped by
    patient mode). Returns 0, 3 when stopped resumably (budget refusal, cap below the next item's worst case, outage
    breaker, tool timeout, wait ceiling, a request the server keeps rejecting) or 130 on Ctrl-C.

    Patient mode (``patient``): a :class:`pcharness.llm.WaitPolicy` with the ceiling
    ``max_wait_h`` is attached to every client of the batch; ``<exp_dir>/WAITING.json`` exists while a request waits
    and every probe logs a ``PCH_WAIT`` line through ``log``. Rows, ``run.json`` config and ``experiment.json`` record
    ``infra_attempts`` and ``wait_s`` (``experiment.json``: totals over every invocation).

    Run provenance: each ``run.json`` config gets ``harness`` and ``prompt_sha256`` (the system prompt text);
    ``experiment.json`` gets the distinct ``prompt_sha256`` values and, on a live route, ``calls_charged_total``
    (every charged attempt of every invocation).

    Parallel workers: several processes may run disjoint ``todo`` lists into the same
    ``exp_dir``. Every ``results.jsonl`` append and ``experiment.json`` update holds the directory lock, and the
    counters are added as deltas (this process's charges since its last save), so the totals stay exact.
    ``waiting_name``: the waiting file's name (default ``WAITING.json``; a worker uses its own)."""
    from dataclasses import replace

    from pcharness.agent import Agent, ImageRetention, PromptConfig
    from pcharness.eval.bench.expio import harness_info, read_experiment, update_experiment
    from pcharness.llm.base import WAITING_FILE, WaitPolicy

    live = is_live(llm)
    wfile = exp_dir / (waiting_name or WAITING_FILE)
    policy = WaitPolicy(float(max_wait_h) * 3600.0, waiting_file=wfile, log=log) if patient else None
    if wfile.exists():   # left by a process that was killed while waiting
        wfile.unlink()
    shared_llm = None
    if live and llm_factory is None:
        from pcharness.agent.backends import make_llm

        imgs = [fe.budget(i)[1] for i in todo]
        shared_llm = make_llm(llm, max_requests=max(fe.hard_max_requests(i) for i in todo),
                              max_images=None if any(m is None for m in imgs) else max(imgs),
                              budget_profile=budget_profile, profile_exp=exp, experiment_calls=approved_calls)
        if policy is not None and hasattr(shared_llm, "wait_policy"):
            shared_llm.wait_policy = policy
    if policy is not None:
        log(f"patient mode: uncontrolled LLM failures (outages, 429/5xx, empty bodies, out of credit) are waited out "
            f"and retried in place, up to {max_wait_h:g} h of waiting; while waiting {wfile} exists "
            f"and each probe logs a {WAIT_LOG_PREFIX} line (--no-patient: bounded retries)")
    harness = harness_info()
    exp0 = read_experiment(exp_dir)
    calls_before = int(exp0.get("calls_charged_total") or 0)
    prompt_shas: set[str] = set(exp0.get("prompt_sha256") or [])
    saved = {"calls": 0, "infra": 0, "wait": 0.0}   # this process's counters already added to experiment.json

    def calls_now() -> int:
        return _session_calls(shared_llm) if shared_llm is not None else 0

    def save_experiment() -> None:
        def upd(cur: dict[str, Any]) -> None:
            cur["prompt_sha256"] = sorted(set(cur.get("prompt_sha256") or []) | prompt_shas)
            if shared_llm is not None:
                c = calls_now()
                cur["calls_charged_total"] = int(cur.get("calls_charged_total") or 0) + c - saved["calls"]
                saved["calls"] = c
            cur["patient"] = policy is not None
            cur["max_wait_h"] = float(max_wait_h) if policy is not None else None
            if policy is not None:
                ia, ws = policy.infra_attempts, policy.total_wait_s
                cur["infra_attempts"] = int(cur.get("infra_attempts") or 0) + ia - saved["infra"]
                cur["wait_s"] = round(float(cur.get("wait_s") or 0.0) + ws - saved["wait"], 1)
                saved["infra"], saved["wait"] = ia, ws

        update_experiment(exp_dir, upd)

    def summary(n_done: int, n_left: int) -> str:
        used = calls_now()
        waits = (f"; {policy.infra_attempts} uncharged infra attempt(s), waited {policy.total_wait_s:.0f} s"
                 if policy is not None and policy.infra_attempts else "")
        return (f"done {n_done}/{len(todo)} items this invocation, {n_left} remaining; calls charged this "
                f"invocation {used}" + (f" (experiment total {calls_before + used})" if shared_llm is not None
                                        else "") + waits)

    pcfg = PromptConfig(reasoning_effort=reasoning_effort, max_completion_tokens=max_completion_tokens)
    api_fail_streak = 0
    n_done = 0
    for n, it in enumerate(todo, 1):
        mr, mi = fe.budget(it)
        hard = max(mr, int(fe.hard_max_requests(it)))
        if shared_llm is not None:
            st = shared_llm.budget_status(f"{exp}.preflight")
            left = min(st.session_left, st.day_left)
            # patient mode charges only completions, so an item needs at most its ceiling; with bounded retries
            # every attempt is charged
            att = 1 if policy is not None else max(1, int(getattr(shared_llm, "max_attempts", 1) or 1))
            if left < hard * att:
                save_experiment()
                need = f"{hard} requests" if policy is not None else f"{hard} requests x {att} attempts = {hard * att}"
                log(f"stopped before {it.key}: {left} calls left under the cap (--confirm-calls / session / day), "
                    f"this item may need up to {need}; "
                    + summary(n_done, len(todo) - n_done)
                    + "; rerun the same command (with a new --confirm-calls) to resume")
                return 3
        if policy is not None:
            policy.item = it.key
        rd = exp_dir / it.key
        if rd.exists():
            dest = incomplete_dir(rd)
            rd.rename(dest)
            log(f"  renamed the unfinished run dir of {it.key} to {dest.name}")
        run_id = fe.run_id(exp, it)
        config = dict(fe.config(it, run_id, mr, mi), harness=harness, hard_max_requests=hard,
                      patient=policy is not None)
        row: dict[str, Any] = {"exp": exp, "run_key": it.key, **fe.row_fields(it), "llm": llm, "live": live,
                               "run_id": run_id, "run_dir": None, "max_requests": mr, "hard_max_requests": hard,
                               "max_images": mi, "error": None}
        t0 = time.time()
        eng = None
        stop: str | None = None
        detail: str | None = None
        building = True
        try:
            ep = fe.build(it, rd, run_id, config)
            if ep.hard_max_requests is None:
                ep = replace(ep, hard_max_requests=max(ep.max_requests, hard - (mr - ep.max_requests)))
            building = False
            eng = ep.engine
            row["run_dir"] = it.key
            if llm_factory is not None:
                model = llm_factory(it, mr, mi)
            elif shared_llm is not None:
                model = shared_llm
            else:
                model = fe.offline_llm(it, mr, mi)
            if policy is not None and hasattr(model, "wait_policy"):
                model.wait_policy = policy
            agent = Agent(eng, model, replace(pcfg, options=tuple(ep.prompt_options)) if ep.prompt_options else pcfg,
                          ImageRetention(keep_last=keep_images))
            sha = hashlib.sha256(agent.system_prompt.encode("utf-8")).hexdigest()
            prompt_shas.add(sha)
            eng.set_config("prompt_sha256", sha)
            out, stop, detail = _run_agent(agent, ep, tool_timeout_s,
                                           waiting=(lambda: policy.waiting) if policy is not None else None)
            if out is not None:
                row.update(state=out.state, outcome=out.outcome, reason=out.reason, requests=out.requests,
                           attempts=out.attempts, turns=out.turns, actions=out.actions, images=out.images,
                           usage=out.usage, protocol_errors=len(out.protocol_errors),
                           infra_attempts=out.infra_attempts, wait_s=out.wait_s)
                if out.infra:
                    row["infra"] = out.infra
                if stop != "tool_timeout":
                    eng.set_config("infra_attempts", out.infra_attempts)
                    eng.set_config("wait_s", out.wait_s)
        except fe.skip_errors as e:
            row.update(state=None, outcome="skipped", reason=f"{fe.skip_reason}: {e}"[:500])
            row["run_dir"] = None
            if eng is None and rd.exists():
                shutil.rmtree(rd)
        except KeyboardInterrupt:
            stop = "interrupted"
        except Exception as e:  # noqa: BLE001  (infra failure or task error: recorded, the batch continues)
            if building and isinstance(e, fe.task_errors):
                row.update(state=None, outcome="task_error", reason=f"task: {type(e).__name__}: {e}"[:500],
                           error=f"{type(e).__name__}: {e}"[:500])
                row["run_dir"] = None
                if eng is None and rd.exists():
                    shutil.rmtree(rd)
            else:
                row.update(state="FAILED", outcome="failed", reason=f"runner: {type(e).__name__}: {e}"[:500],
                           error=f"{type(e).__name__}: {e}"[:500])
                if eng is not None and eng.state.value not in ("FINISHED", "CANCELLED", "FAILED"):
                    try:
                        eng.fail(f"runner exception: {type(e).__name__}: {e}")
                    except Exception:  # noqa: BLE001
                        pass
        finally:
            if eng is not None and stop != "tool_timeout":
                if stop == "interrupted" and eng.state.value not in ("FINISHED", "CANCELLED", "FAILED"):
                    try:
                        eng.request_cancel()
                    except Exception:  # noqa: BLE001
                        pass
                eng.close()
        if stop == "interrupted":
            save_experiment()
            log(f"interrupted during {it.key}: no row written, it re-runs on resume; "
                + summary(n_done, len(todo) - n_done))
            return EXIT_INTERRUPTED
        if policy is not None and policy.stop is not None:
            # the wait ceiling, or a request the server keeps rejecting: not the model's failure, no row
            save_experiment()
            what = "wait ceiling reached" if policy.stop == "wait_ceiling" else "the server keeps rejecting requests"
            log(f"stopped during {it.key} ({what}): {policy.stop_detail}; no row written, it re-runs on resume; "
                + summary(n_done, len(todo) - n_done) + "; rerun the same command to resume")
            return 3
        row["wall_s"] = round(time.time() - t0, 3)
        refused = row.get("outcome") == "budget_refused" or (row.get("reason") == "budget refused"
                                                              and not row.get("turns"))
        if stop == "tool_timeout":
            row.update(state=None, outcome="tool_timeout",
                       reason=f"tool {detail} ran longer than {tool_timeout_s:g} s (watchdog); runner stopped")
            row["status"] = "tool_timeout"
        elif refused:
            row["status"] = "budget_refused"
        elif row.get("outcome") in ("skipped", "task_error"):
            row["status"] = row["outcome"]
        elif row.get("infra") == "api_failure":
            row["status"] = "api_failure"
        elif row.get("infra") == "cancelled" or row.get("outcome") == "cancelled":
            row["status"] = "cancelled"
        else:
            row["status"] = "done"
        if stop != "tool_timeout":
            fe.finish(it, row, rd)
        append_result(exp_dir, row)
        n_done += 1
        save_experiment()
        log(f"[{n}/{len(todo)}] {it.key}: {row.get('outcome')} ({str(row.get('reason') or '')[:80]}) requests="
            f"{row.get('requests')} wall={row['wall_s']}s")
        if stop == "tool_timeout":
            log(f"tool watchdog: {detail} ran longer than {tool_timeout_s:g} s in {it.key}; the stuck tool thread "
                f"cannot be killed, so the batch stops here (row status tool_timeout, re-run on resume); "
                + summary(n_done, len(todo) - n_done) + "; rerun the same command to resume")
            return 3
        if refused:
            log("the LLM budget (session/day) refused the request: batch stopped; "
                + summary(n_done, len(todo) - n_done) + "; rerun the same command to resume")
            return 3
        api_fail_streak = api_fail_streak + 1 if row["status"] == "api_failure" else 0
        if api_fail_streak >= API_FAILURE_BREAKER:
            log(f"stopped: {api_fail_streak} consecutive items ended in api_failure (the LLM route looks down); "
                + summary(n_done, len(todo) - n_done) + "; rerun the same command to resume (those items re-run)")
            return 3
    save_experiment()
    log(f"done: {exp_dir}" + (f" ({summary(n_done, 0)})" if shared_llm is not None else ""))
    return 0



def add_robustness_args(ap: argparse.ArgumentParser) -> None:
    """CLI options shared by the eval runners: ``--confirm-calls``, ``--retry-failed``, ``--tool-timeout-s``,
    ``--no-patient``, ``--max-wait-h``."""
    ap.add_argument("--confirm-calls", type=int, default=None, metavar="N",
                    help="approved call cap of this invocation (required for a live route). Patient mode (default) "
                         "charges only attempts that bring a completion; with --no-patient every attempt, retries "
                         "included, counts. May be below the printed worst case: the batch then stops cleanly (exit "
                         "3, resumable) before the first item whose worst case (its hard request ceiling; with "
                         "--no-patient x max_attempts) no longer fits. experiment.json keeps calls_charged_total "
                         "across invocations")
    ap.add_argument("--no-patient", action="store_true",
                    help="bounded retries (3 attempts, each charged; 3 consecutive api_failure items stop the batch) "
                         "instead of patient mode, where outages, 429/5xx, empty bodies and out-of-credit states are "
                         "waited out and retried in place (WAITING.json in the experiment dir and PCH_WAIT log "
                         "lines while waiting; uncharged failed attempts)")
    ap.add_argument("--max-wait-h", type=float, default=DEFAULT_MAX_WAIT_H, metavar="H",
                    help=f"patient mode: stop (exit 3, resumable, no row for the current item) once this invocation "
                         f"has waited H hours in total (default {DEFAULT_MAX_WAIT_H:g})")
    ap.add_argument("--retry-failed", action="store_true",
                    help="also re-run items whose episode failed in the runner (outcome failed) and task_error "
                         "items; infra rows (api_failure, cancelled, incomplete, tool_timeout, budget_refused) "
                         "always re-run on resume")
    ap.add_argument("--tool-timeout-s", type=float, default=DEFAULT_TOOL_TIMEOUT_S, metavar="S",
                    help=f"tool watchdog: one action running longer stops the batch with status tool_timeout "
                         f"(default {DEFAULT_TOOL_TIMEOUT_S:g}; 0 disables)")




__all__ = ["API_FAILURE_BREAKER", "DEFAULT_MAX_WAIT_H", "DEFAULT_TOOL_TIMEOUT_S", "EXIT_INTERRUPTED",
           "LIVE_MAX_ATTEMPTS", "RESERVED_EXP", "UNCHECKED", "BatchFrontend", "Episode", "add_robustness_args",
           "budget_gate", "call_estimate", "confirm_gate", "episode_loop", "incomplete_dir", "is_live",
           "load_ref", "locked_diff_text", "locked_mismatch", "pending", "retry_note"]
