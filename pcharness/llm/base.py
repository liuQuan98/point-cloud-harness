"""Shared dispatch core: request hashing, cache, dispatch-time budget reservation, ledger, concurrency, retries,
cancellation. :class:`LLMClient` (HTTP), :class:`MockLLM` and :class:`ScriptedReplayLLM` subclass it and only
implement :meth:`BaseLLM._send`, so all three have identical budget, ledger and cancel semantics.

Retries: by default a failed attempt is retried up to ``max_attempts`` with a short exponential backoff (chat, GUI,
consulting). The benchmark runner attaches a :class:`WaitPolicy` (patient mode):
uncontrolled failures (transport errors, 429, 5xx, HTTP 200 error/empty bodies, transient 400, and the
account states ``out_of_credit``) are then waited out and retried in place until a completion arrives or the policy's
wait ceiling is reached; attempts without a completion are refunded (ledger ``infra_attempt``).

"""

from __future__ import annotations

import json
import logging
import os
import random
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .budget import Budget, BudgetStatus, compute_status, refusal_reason
from .cache import RequestCache
from .ledger import Ledger, SlotSemaphore, local_day, run_lock
from .types import GenConfig, LLMResponse, Message, is_cancelled, request_hash, wait_or_cancel

log = logging.getLogger("pcharness.llm")


@dataclass
class AttemptOutcome:
    """What one attempt produced. ``kind``: ``response`` (a parsed reply), ``retryable`` (transport error, 429,
    5xx, an HTTP 200 body with ``error`` or without ``choices``, an HTTP 400 matching the route's
    ``transient_400_markers``), ``fatal`` (other failure, not retried) or ``cancelled``."""

    kind: str
    status: str = "api_failure"
    text: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    finish_reason: str | None = None
    model: str | None = None
    http_status: int | None = None
    error: str | None = None
    error_kind: str | None = None
    retry_after_s: float | None = None


class PrepareError(RuntimeError):
    """Raised by :meth:`BaseLLM._prepare` when a call cannot be attempted (e.g. no key); nothing is charged."""


#: Patient-mode backoff after uncontrolled failures of one request (s): 30 s, 1, 2, 5, 10, 30 min, then every 30 min.
WAIT_SCHEDULE_S: tuple[float, ...] = (30.0, 60.0, 120.0, 300.0, 600.0, 1800.0)
#: Patient-mode probe interval for account states (``out_of_credit``), from the first failure on.
ACCOUNT_PROBE_S = 1800.0
#: Default wait ceiling of one runner invocation (``--max-wait-h``).
DEFAULT_MAX_WAIT_H = 36.0
#: Every patient-mode log line starts with this token (a log monitor can watch for it).
WAIT_LOG_PREFIX = "PCH_WAIT"
#: Name of the file a runner keeps in its experiment dir while a request waits.
WAITING_FILE = "WAITING.json"
#: Wait kinds: ``outage`` (transport error, timeout, 429, 5xx, HTTP 200 error/empty body, transient 400),
#: ``out_of_credit`` (HTTP 401/402/403 or a body naming quota/credit/balance/billing/insufficient funds) and
#: ``rejected`` (another 4xx: the server rejects the request; a harness problem after ``max_rejected`` attempts).
WAIT_KINDS = ("outage", "out_of_credit", "rejected")


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


@dataclass
class WaitState:
    """One request's wait (from its first uncontrolled failure until it ends)."""

    kind: str
    since: float
    reason: str
    attempts: int = 0          # failed attempts of this request
    backoff_n: int = 0         # outage / rejected failures so far (index into the schedule)
    rejected: int = 0          # rejected (other 4xx) attempts of this request
    waited_s: float = 0.0      # seconds slept in this wait
    http_status: int | None = None
    next_probe: float | None = None


class WaitPolicy:
    """Patient mode: wait out uncontrolled failures and retry the same request in
    place. Attach it to a client (``client.wait_policy = policy``); the client calls :meth:`classify`,
    :meth:`next_delay`, :meth:`announce`, :meth:`slept` and :meth:`end` from its retry loop, using its own (injectable)
    ``sleep`` and ``clock``.

    - Backoff (``outage``, ``rejected``): :data:`WAIT_SCHEDULE_S`, the last value repeated; a server ``retry-after`` is
      honoured up to ``max_retry_after_s`` (30 min). ``out_of_credit`` probes every ``account_probe_s`` (30 min) from
      the start.
    - ``rejected`` (an HTTP 4xx that is neither transient nor an account state): after ``max_rejected`` attempts the
      policy stops (:attr:`stop` ``"rejected"``).
    - Wait ceiling: once the total wait of this policy (every request of the invocation) reaches ``max_wait_s`` the
      policy stops (:attr:`stop` ``"wait_ceiling"``); the last sleep is shortened so a final probe lands at the
      ceiling.
    - While waiting, ``waiting_file`` (e.g. ``<exp_dir>/WAITING.json``) holds :meth:`waiting_record`; it is removed
      when the wait ends (success, stop, cancel). Every probe logs one line through ``log``, starting
      :data:`WAIT_LOG_PREFIX` (:meth:`wait_line`).

    :attr:`item` is set by the runner (the run key shown in the file and the log lines). Counters:
    :attr:`total_wait_s`, :attr:`infra_attempts` (refunded attempts), :attr:`waits` (requests that had to wait).
    """

    def __init__(self, max_wait_s: float = DEFAULT_MAX_WAIT_H * 3600.0, *,
                 schedule_s: tuple[float, ...] = WAIT_SCHEDULE_S, account_probe_s: float = ACCOUNT_PROBE_S,
                 max_retry_after_s: float = 1800.0, max_rejected: int = 3, waiting_file: str | Path | None = None,
                 log: Callable[[str], None] | None = None) -> None:
        if max_wait_s < 0 or not schedule_s or max_rejected < 1:
            raise ValueError("bad wait policy")
        self.max_wait_s = float(max_wait_s)
        self.schedule_s = tuple(float(x) for x in schedule_s)
        self.account_probe_s = float(account_probe_s)
        self.max_retry_after_s = float(max_retry_after_s)
        self.max_rejected = int(max_rejected)
        self.waiting_file = Path(waiting_file) if waiting_file is not None else None
        self.log = log
        self.item: str | None = None
        self.total_wait_s = 0.0
        self.infra_attempts = 0
        self.waits = 0
        self.stop: str | None = None          # "wait_ceiling" | "rejected" once the policy gave up
        self.stop_detail: str | None = None
        self.current: WaitState | None = None

    @property
    def waiting(self) -> bool:
        """True while a request is waiting (between its first uncontrolled failure and its end)."""
        return self.current is not None

    # ------------------------------------------------------------------ decisions
    @staticmethod
    def classify(out: AttemptOutcome) -> str | None:
        """The wait kind of a failed attempt (:data:`WAIT_KINDS`), or None when it is not waited out (a bug in a
        transport, an offline script running out: the request fails as before)."""
        if out.kind not in ("retryable", "fatal"):
            return None
        if out.error_kind == "out_of_credit":
            return "out_of_credit"
        if out.kind == "retryable" or out.error_kind == "bad_json":   # bad_json: HTTP 200 with an empty/non-JSON body
            return "outage"
        if out.http_status in (408, 425):   # request timeout / too early: not a malformed request
            return "outage"
        if out.http_status is not None and 400 <= out.http_status <= 499:
            return "rejected"
        return None

    def begin(self, kind: str, out: AttemptOutcome, now: float) -> WaitState:
        """Start the wait of one request at its first uncontrolled failure."""
        self.waits += 1
        self.current = WaitState(kind, now, out.error or kind, http_status=out.http_status)
        return self.current

    def next_delay(self, st: WaitState, kind: str, out: AttemptOutcome) -> float | None:
        """Seconds to wait before the next attempt, or None to give up (:attr:`stop` set)."""
        st.attempts += 1
        st.kind, st.reason, st.http_status = kind, (out.error or kind), out.http_status
        if kind == "rejected":
            st.rejected += 1
            if st.rejected >= self.max_rejected:
                self.stop = "rejected"
                self.stop_detail = (f"the server rejected the request {st.rejected} times ({out.error}); this is a "
                                    f"harness problem, not the model's")
                return None
        if self.total_wait_s >= self.max_wait_s:
            self.stop = "wait_ceiling"
            self.stop_detail = (f"wait ceiling reached ({self.max_wait_s / 3600:g} h of waiting in this run); last "
                                f"error: {out.error}")
            return None
        if kind == "out_of_credit":
            delay = self.account_probe_s
        else:
            delay = self.schedule_s[min(st.backoff_n, len(self.schedule_s) - 1)]
            st.backoff_n += 1
            if out.retry_after_s is not None:
                delay = max(delay, min(max(0.0, out.retry_after_s), self.max_retry_after_s))
        return max(0.0, min(delay, self.max_wait_s - self.total_wait_s))

    # ------------------------------------------------------------------ reporting
    def waiting_record(self, st: WaitState, now: float) -> dict[str, Any]:
        """The ``WAITING.json`` content: ``{reason, kind, since, attempts, next_probe, item}`` plus ``http_status``,
        ``waited_s`` (this wait), ``total_wait_s`` / ``max_wait_s`` (this invocation), ``updated`` and ``pid``."""
        return {"reason": st.reason, "kind": st.kind, "since": _iso(st.since), "attempts": st.attempts,
                "next_probe": _iso(st.next_probe) if st.next_probe is not None else None, "item": self.item,
                "http_status": st.http_status, "waited_s": round(st.waited_s, 1),
                "total_wait_s": round(self.total_wait_s, 1), "max_wait_s": self.max_wait_s, "updated": _iso(now),
                "pid": os.getpid()}

    def wait_line(self, state: str, st: WaitState, now: float) -> str:
        """One log line: ``PCH_WAIT state=<waiting|resumed|stopped|cancelled|failed|refused> kind=<kind>
        attempts=<n> waited_s=<s> total_wait_s=<s> next_probe=<iso|-> item=<key|-> reason="<text>"``."""
        reason = " ".join(str(st.reason).split())[:200].replace('"', "'")
        nxt = _iso(st.next_probe) if state == "waiting" and st.next_probe is not None else "-"
        return (f"{WAIT_LOG_PREFIX} state={state} kind={st.kind} attempts={st.attempts} waited_s={st.waited_s:.0f} "
                f"total_wait_s={self.total_wait_s:.0f} next_probe={nxt} item={self.item or '-'} "
                f"reason=\"{reason}\"")

    def announce(self, st: WaitState, delay: float, now: float) -> None:
        """Before a sleep: write the waiting file and log the probe line."""
        st.next_probe = now + delay
        if self.waiting_file is not None:
            try:
                self.waiting_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.waiting_file.with_name(self.waiting_file.name + ".tmp")
                tmp.write_text(json.dumps(self.waiting_record(st, now), indent=1), encoding="utf-8")
                os.replace(tmp, self.waiting_file)
            except OSError as e:  # the wait goes on; only the monitor file failed
                log.warning("could not write %s: %s", self.waiting_file, e)
        self._log(self.wait_line("waiting", st, now))

    def slept(self, st: WaitState, seconds: float) -> None:
        """After an uninterrupted sleep of ``seconds``."""
        st.waited_s += seconds
        self.total_wait_s += seconds

    def end(self, st: WaitState, state: str, now: float) -> None:
        """The wait ended (``resumed``, ``stopped``, ``cancelled``, ``failed``, ``refused``): remove the waiting file
        and log the closing line."""
        self.current = None
        if self.waiting_file is not None:
            try:
                self.waiting_file.unlink(missing_ok=True)
            except OSError as e:
                log.warning("could not remove %s: %s", self.waiting_file, e)
        self._log(self.wait_line(state, st, now))

    def _log(self, line: str) -> None:
        log.info("%s", line)
        if self.log is not None:
            self.log(line)


def _sum_usage(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0) + v
    return out


def new_session_id() -> str:
    """Default session id: ``$PCH_SESSION_ID`` if set, else ``<local time>-<pid>`` (one session per process)."""
    return os.environ.get("PCH_SESSION_ID") or f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"


class BaseLLM:
    """Common ``complete()`` implementation. Subclasses implement ``_send`` (and optionally ``_prepare``).

    Args:
        model, route: names recorded in the ledger and hashed into requests (model only).
        budget: default :class:`Budget` for every run (see :meth:`set_run_budget` for per-run overrides).
        ledger_path: JSONL ledger file; relative paths resolve against the repository root; None = in-memory
            (mocks/tests only; session/day limits then hold only within the process).
        cache: optional :class:`RequestCache`; hits are served without charge and marked ``cached=True``.
        session_id: session key for the session budget (default :func:`new_session_id`).
        max_attempts: attempts per call, retries included (each charged to the session/day/experiment counts and the
            ledger; only the first counts against the run's request limit).
        lock_dir: directory for concurrency-slot lock files (default: next to the ledger; in-process if no ledger).
        sleep: ``sleep(seconds, cancel_token) -> cancelled?`` used for backoff (tests inject a no-op).
        clock: epoch-seconds clock for ledger timestamps, day boundaries and wall budgets.
        seed: seed of the backoff-jitter RNG (determinism).
        image_detail: route default ``detail`` for images (hashed into requests).
        wait_policy: a :class:`WaitPolicy` for patient mode (benchmark runner; may also be
            set later as the ``wait_policy`` attribute). None (chat, GUI, consulting): bounded retries as above.
    """

    def __init__(self, *, model: str, route: str, budget: Budget | None = None,
                 ledger_path: str | Path | None = None, cache: RequestCache | None = None,
                 session_id: str | None = None, max_attempts: int = 3, lock_dir: str | Path | None = None,
                 sleep: Callable[[float, Any], bool] | None = None, clock: Callable[[], float] | None = None,
                 seed: int = 0, image_detail: str | None = None, backoff_base_s: float = 2.0,
                 backoff_max_s: float = 60.0, max_retry_after_s: float = 120.0,
                 wait_policy: WaitPolicy | None = None) -> None:
        from .client import resolve_repo_path

        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.model = model
        self.route = route
        self.budget = budget or Budget()
        self.ledger = Ledger(resolve_repo_path(ledger_path) if ledger_path is not None else None)
        self.cache = cache
        self.session_id = session_id or new_session_id()
        self.max_attempts = max_attempts
        self.image_detail = image_detail
        if lock_dir is None and self.ledger.path is not None:
            lock_dir = self.ledger.path.parent / "llm_locks"
        self._lock_dir = resolve_repo_path(lock_dir) if lock_dir is not None else None
        self._sleep = sleep or (lambda s, tok: wait_or_cancel(tok, s))
        self._clock = clock or time.time
        self._rng = random.Random(seed)
        self._backoff_base_s = backoff_base_s
        self._backoff_max_s = backoff_max_s
        self._max_retry_after_s = max_retry_after_s
        self._run_budgets: dict[str, Budget] = {}
        self._run_starts: dict[str, float] = {}
        self._run_paused: dict[str, float] = {}   # seconds each run spent waiting (patient mode; off its wall time)
        self.wait_policy = wait_policy

    # ------------------------------------------------------------------ budget API
    def set_run_budget(self, run_id: str, budget: Budget) -> None:
        """Use ``budget`` instead of the default for ``run_id`` (e.g. ``max_requests``)."""
        self._run_budgets[run_id] = budget

    def budget_for(self, run_id: str) -> Budget:
        """The budget in force for ``run_id``."""
        return self._run_budgets.get(run_id, self.budget)

    def begin_run(self, run_id: str, t0: float | None = None) -> None:
        """Start the run's wall-time clock at ``t0`` (epoch s, default now) instead of at its first dispatch."""
        self._run_starts[run_id] = self._clock() if t0 is None else t0

    def budget_status(self, run_id: str) -> BudgetStatus:
        """Remaining budget for ``run_id`` from the persistent ledger (includes other processes' charges)."""
        with self.ledger.transaction() as led:
            now = self._clock()
            return compute_status(self.budget_for(run_id), led.counts, run_id, self.session_id, local_day(now), now,
                                  self._run_starts.get(run_id), self._run_paused.get(run_id, 0.0))

    def paused_s(self, run_id: str) -> float:
        """Seconds ``run_id`` spent waiting out outages (patient mode); excluded from its wall-time budget."""
        return self._run_paused.get(run_id, 0.0)

    # ------------------------------------------------------------------ subclass hooks
    def _prepare(self) -> Any:
        """Per-call setup before anything is charged (LLMClient reads the key here). Returns an opaque context."""
        return None

    def _redact(self, ctx: Any, text: str | None) -> str | None:
        """Remove secrets from diagnostic text (identity by default)."""
        return text

    def _send(self, messages: list[Message], gen: GenConfig, ctx: Any, cancel_token: Any,
              attempt: int) -> AttemptOutcome:  # pragma: no cover - abstract
        raise NotImplementedError

    # ------------------------------------------------------------------ main entry
    def complete(self, messages: list[Message], gen: GenConfig | None = None, purpose: str = "unspecified",
                 run_id: str = "default", cancel_token: Any = None) -> LLMResponse:
        """Send one chat completion under the run's budget and return an :class:`LLMResponse`.

        Never raises for API, budget or cancel outcomes; those are statuses. Raises ``TypeError``/``ValueError`` for
        malformed messages (programming errors). Order: cancel check -> request hash -> cache -> per-run lock ->
        concurrency slot -> for each attempt {budget check + charge under the ledger lock -> send -> record}.
        A malformed model answer is a ``success`` here; retrying it is the caller's decision.
        """
        gen = gen or GenConfig()
        t0 = time.monotonic()
        rhash = request_hash(self.model, messages, gen, self.image_detail)
        img_hashes: list[str] = []
        for m in messages:
            for p in m.images():
                if p.sha256 not in img_hashes:
                    img_hashes.append(p.sha256)
        n_images = sum(len(m.images()) for m in messages)
        base = {"session_id": self.session_id, "run_id": run_id, "purpose": purpose, "request_hash": rhash,
                "route": self.route, "model": self.model}

        def resp(status: str, attempts: int, **kw: Any) -> LLMResponse:
            r = LLMResponse(status=status, text=kw.pop("text", None), usage=kw.pop("usage", {}),
                            latency_s=round(time.monotonic() - t0, 3), attempts=attempts, request_hash=rhash,
                            images=n_images, model=kw.pop("model", None) or self.model, **kw)
            log.info("llm %s run=%s purpose=%s hash=%s status=%s attempts=%d cached=%s latency=%.2fs", self.route,
                     run_id, purpose, rhash[:12], r.status, r.attempts, r.cached, r.latency_s)
            return r

        if is_cancelled(cancel_token):
            return resp("cancelled", 0, error="cancelled before dispatch")

        if self.cache is not None:
            hit = self.cache.get(rhash)
            if hit is not None:
                self._record({**base, "event": "cache_hit", "status": hit.get("status"), "usage": hit.get("usage"),
                              "images": n_images, "cached": True})
                return resp(hit.get("status", "success"), 0, text=hit.get("text"), usage=hit.get("usage") or {},
                            finish_reason=hit.get("finish_reason"), model=hit.get("model"), cached=True)

        try:
            ctx = self._prepare()
        except PrepareError as e:
            return resp("api_failure", 0, error=str(e))

        budget = self.budget_for(run_id)
        sem = SlotSemaphore(self._lock_dir, min(budget.max_concurrency, self._route_concurrency()),
                            mem_key=f"ledger:{id(self.ledger)}")
        with run_lock(run_id, cancel_token, budget.slot_wait_s) as rl:
            if rl != "ok":
                return resp("cancelled" if rl == "cancelled" else "api_failure", 0,
                            error="cancelled while waiting" if rl == "cancelled" else "timed out waiting for the run")
            with sem.slot(cancel_token, budget.slot_wait_s) as sl:
                if sl != "ok":
                    return resp("cancelled" if sl == "cancelled" else "api_failure", 0,
                                error="cancelled while waiting" if sl == "cancelled"
                                else "timed out waiting for a concurrency slot")
                return self._attempt_loop(messages, gen, ctx, cancel_token, run_id, budget, base, img_hashes,
                                          n_images, resp)

    def _route_concurrency(self) -> int:
        return 1_000_000

    def _attempt_loop(self, messages, gen, ctx, cancel_token, run_id, budget, base, img_hashes, n_images, resp):
        """Attempts of one request. Without a wait policy: at most ``max_attempts``, short backoff, every attempt
        charged. With one (patient mode): uncontrolled failures are waited out without
        an attempt limit (the policy decides when to give up), and attempts without a completion are refunded."""
        usage: dict[str, int] = {}
        sent = 0
        infra = 0
        waited = 0.0
        last: AttemptOutcome | None = None
        policy: WaitPolicy | None = self.wait_policy
        wait: WaitState | None = None
        ended = "failed"     # how a started wait ends unless a return below says otherwise

        def done(status: str, **kw: Any) -> LLMResponse:
            return resp(status, sent, usage=usage, infra_attempts=infra, wait_s=round(waited, 3), **kw)

        attempt = 0
        try:
            while True:
                attempt += 1
                if is_cancelled(cancel_token):
                    ended = "cancelled"
                    return done("cancelled", error="cancelled before dispatch")
                # ---- dispatch-time budget check and charge, atomically under the ledger lock
                with self.ledger.transaction() as led:
                    now = self._clock()
                    day = local_day(now)
                    st = compute_status(budget, led.counts, run_id, self.session_id, day, now,
                                        self._run_starts.get(run_id), self._run_paused.get(run_id, 0.0))
                    seen = led.counts.runs[run_id].image_hashes if run_id in led.counts.runs else set()
                    new = [h for h in img_hashes if h not in seen]
                    reason = refusal_reason(budget, st, len(new), retry=attempt > 1)
                    stamp = {"t": datetime.fromtimestamp(now).astimezone().isoformat(timespec="milliseconds"),
                             "ts": round(now, 3), "day": day}
                    if reason is not None:
                        led.append({**base, **stamp, "event": "refused", "attempt": attempt,
                                    "status": "budget_exhausted", "reason": reason, "images": n_images,
                                    "cached": False})
                        prior = f"; previous attempt: {last.error}" if last is not None and last.error else ""
                        ended = "refused"
                        return done("budget_exhausted", error=reason + prior)
                    led.append({**base, **stamp, "event": "dispatch", "attempt": attempt, "images": n_images,
                                "images_new": len(new), "images_new_sha": new, "cached": False,
                                "budget_scope": budget.scope})
                charge_day = day
                sent += 1
                ta = time.monotonic()
                tc = self._clock()
                try:
                    out = self._send(messages, gen, ctx, cancel_token, attempt)
                except Exception as e:  # a bug in a transport must not leak the key or skip the ledger
                    out = AttemptOutcome("fatal", error=f"{type(e).__name__}: {e}", error_kind=type(e).__name__)
                out.error = self._redact(ctx, out.error)
                if out.kind == "cancelled" or is_cancelled(cancel_token):
                    # the text of a late response is never applied; its usage (if any) is kept for accounting
                    msg = out.error if out.kind == "cancelled" and out.error else \
                        "cancelled in flight; late response discarded"
                    out = AttemptOutcome("cancelled", status="cancelled", usage=out.usage, error=msg)
                usage = _sum_usage(usage, out.usage)
                now = self._clock()
                rec = {**base, "t": datetime.fromtimestamp(now).astimezone().isoformat(timespec="milliseconds"),
                       "ts": round(now, 3), "day": local_day(now), "event": "result", "attempt": attempt,
                       "status": out.status if out.kind in ("response", "cancelled") else "api_failure",
                       "kind": out.kind, "usage": out.usage, "latency_s": round(time.monotonic() - ta, 3),
                       "http_status": out.http_status, "finish_reason": out.finish_reason,
                       "error_kind": out.error_kind, "images": n_images, "cached": False}
                refund = policy is not None and out.kind in ("retryable", "fatal")
                if refund:  # no completion: costs nothing, not charged to the experiment cap (section 29.1)
                    rec.update(infra_attempt=True, charge_day=charge_day, budget_scope=budget.scope)
                self._record(rec)
                if refund:
                    infra += 1
                    policy.infra_attempts += 1
                    # the failed attempt's own duration (e.g. a timeout) is outage time, off the run's wall budget
                    self._run_paused[run_id] = self._run_paused.get(run_id, 0.0) + max(0.0, now - tc)
                if out.kind == "cancelled":
                    ended = "cancelled"
                    return done("cancelled", error=out.error)
                if out.kind == "response":
                    ended = "resumed"
                    r = done(out.status, text=out.text, finish_reason=out.finish_reason, model=out.model)
                    if self.cache is not None:
                        self.cache.put(r)
                    return r
                last = out
                kind = policy.classify(out) if policy is not None else None
                if kind is None:
                    if out.kind == "fatal" or policy is not None or attempt >= self.max_attempts:
                        break
                    delay = self._backoff_delay(attempt, out.retry_after_s)
                else:
                    if wait is None:
                        wait = policy.begin(kind, out, now)
                    delay = policy.next_delay(wait, kind, out)
                    if delay is None:
                        ended = "stopped"
                        return done("api_failure", error=policy.stop_detail or out.error)
                    policy.announce(wait, delay, now)
                ended = "cancelled"   # a KeyboardInterrupt raised inside the sleep ends the wait as cancelled
                if self._sleep(delay, cancel_token):
                    return done("cancelled", error="cancelled during retry backoff")
                ended = "failed"
                if wait is not None:
                    policy.slept(wait, delay)
                    waited += delay
                    self._run_paused[run_id] = self._run_paused.get(run_id, 0.0) + delay
        finally:
            if wait is not None:
                policy.end(wait, ended, self._clock())
        assert last is not None
        return done("api_failure", error=last.error)

    def _backoff_delay(self, attempt: int, retry_after_s: float | None) -> float:
        """Exponential backoff with +-25% jitter; a server ``retry-after`` (capped) replaces the exponential term."""
        if retry_after_s is not None:
            base = min(max(0.0, retry_after_s), self._max_retry_after_s)
            return base * (1.0 + 0.25 * self._rng.random())  # never earlier than the server asked
        base = min(self._backoff_max_s, self._backoff_base_s * 2 ** (attempt - 1))
        return base * (0.75 + 0.5 * self._rng.random())

    def _record(self, rec: dict[str, Any]) -> None:
        if "t" not in rec:
            now = self._clock()
            rec = {**rec, "t": datetime.fromtimestamp(now).astimezone().isoformat(timespec="milliseconds"),
                   "ts": round(now, 3), "day": local_day(now)}
        self.ledger.append(rec)
