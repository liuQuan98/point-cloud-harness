"""The agent loop: one model request -> one ``pch/1`` reply (one action, or a batch of up to ``engine.max_batch``
actions) -> one engine observation per step.

```python
agent = Agent(engine, llm, PromptConfig(), ImageRetention(keep_last=3))
outcome = agent.run("Find the board ...", max_requests=8)      # EpisodeOutcome
# or, for GUI stepping:
agent.start(task, max_requests=8); while agent.step(): ...
```

Everything the model says goes through ``Engine.execute(text, actor="agent")``, so invalid output becomes an error
observation with a contract error code (and costs the request it used). The loop adds what the engine does not know:

- **Budget**: the engine's ``budget_hook`` fills each observation's
  ``budget`` block. ``LOW_BUDGET`` at ``requests_left <= 3``; at the last allowed reply, ``must_finalize`` with warn
  ``FINALIZATION_RESERVE``, and the next reply must be ``answer.final`` (else the run ends ``no_answer`` without
  executing it). Soft cap: with ``hard_max_requests`` above ``max_requests`` the
  model still sees ``max_requests`` counting down, but replies past it are allowed up to the hidden ceiling; their
  observations carry ``requests_left: 0`` and the harness note :meth:`Agent.over_budget_note`, and
  ``must_finalize`` comes only at the ceiling. Images: no per-run cap by default (``max_images`` None,
  ``images_left`` null). Requests left = min(own count, ledger), so cache hits cannot overspend turns. When the
  ``pcharness.llm`` session or day budget (not the run's) refuses, the run ends ``budget_refused`` with reason
  ``llm session budget exhausted`` / ``llm day budget exhausted``; the run's own budget running out stays
  ``no_answer`` / ``request budget exhausted``.
- **Invalid output:** two consecutive replies rejected at the text/envelope stage, or a batch refused with
  ``BATCH_TOO_LONG`` (not ``FINAL_IN_BATCH``: the other actions ran), end the run (``no_answer``, reason ``REPEATED_FAILURE``). The engine
  itself ends runs on two identical failures.
- **Requests**: ``max_requests`` counts model requests, one per reply; the transport
  retries of a request (5xx, timeouts, 429, transient 400) are charged to the ledger and the session/experiment cap
  but not to the run (``EpisodeOutcome.attempts`` counts them). A run ended by an API failure or an unexpected cancel
  carries ``EpisodeOutcome.infra`` (``api_failure`` / ``cancelled``) so runners can tell infra from model failures.
  Patient mode (the benchmark runner attaches a ``pcharness.llm.WaitPolicy`` to the client):
  an outage is waited out inside the one ``complete()`` call, so the episode just continues with the same request;
  the refunded attempts and the wait are counted in ``EpisodeOutcome.infra_attempts`` / ``wait_s`` (not in
  ``attempts``), and the wait is excluded from the run's wall-time budget (``pcharness.llm`` budget status).
- **Interrupts:** :meth:`Agent.request_pause` takes effect after the current step; :meth:`Agent.cancel` cancels the
  in-flight request and the engine run; with
  ``PromptConfig.interrupt_on_human`` a human message cancels the in-flight request and resends with the message
  appended as an unsolicited observation (one extra request). Otherwise human input waits in the engine's queue and
  arrives in the next observation.
- **Truncation and refusals** are reported (``warning`` events, a harness note to the model) and the text is still
  executed as-is: never repaired.

Events emitted here: ``llm_request``, ``llm_response`` (``LLMResponse.to_event_payload()``),
``budget``, ``warning`` and, for a rejected non-final reply under ``must_finalize``, ``action_proposed`` +
``action_rejected``.
"""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Sequence

from pcharness.agent.context import Conversation, ImageRetention, observation_block, task_text
from pcharness.agent.prompt import EGO_POSE_OPTION, IMAGE_LIMITS_OPTION, build_system_prompt, estimate_tokens
from pcharness.runtime.batch import BATCH_OPTION, duplicate_of
from pcharness.contracts import Budget as WireBudget
from pcharness.contracts import ErrorCode, EventType, RunState
from pcharness.llm import CancelToken, GenConfig
from pcharness.runtime.errors import ProtocolError
from pcharness.runtime.protocol import parse_reply

log = logging.getLogger("pcharness.agent")
S = RunState
TERMINAL = (S.FINISHED, S.CANCELLED, S.FAILED)

#: Error codes that mean the reply was not one parseable ``pch/1`` object (text and envelope stages).
#: ``FINAL_IN_BATCH`` is not one of them: the batch's other actions ran, only the early answer was held back
#: (counting it would end an episode after two such replies, though the model had an answer).
INVALID_OUTPUT_CODES = frozenset({"INVALID_JSON", "MULTIPLE_ACTIONS", "PROSE_OUTSIDE_JSON", "INVALID_ENVELOPE",
                                  "BATCH_TOO_LONG"})

#: Initial views when the task gives none (same as ``DEFAULT_INITIAL_VIEWS``; not imported).
DEFAULT_INITIAL_VIEWS: tuple[dict[str, Any], ...] = ({"preset": "top", "projection": "ortho", "cutaway": "auto"},
                                                     {"preset": "oblique"})


@dataclass(frozen=True)
class PromptConfig:
    """Conversation and generation settings.

    - ``reasoning_effort``: route value (default ``medium``).
    - ``max_completion_tokens``: reasoning plus one JSON object; generous because a truncated reply wastes a
      whole request (the scarce resource), and tokens are not budgeted.
    - ``low_budget_at``: ``LOW_BUDGET`` when ``1 < requests_left <= low_budget_at``.
    - ``max_invalid_in_row``: consecutive invalid replies that end the run (``REPEATED_FAILURE``).
    - ``interrupt_on_human``: a human message during an in-flight request cancels and resends it.
    - ``purpose``: ledger purpose of each request.
    - ``options``: extra prompt option flags for this run (``@if opt:NAME``), e.g. ``("benchmark",)`` for benchmark
      mode. The run's own flags come from :func:`prompt_options`.
    """

    reasoning_effort: str = "medium"
    max_completion_tokens: int = 16000
    low_budget_at: int = 3
    max_invalid_in_row: int = 2
    interrupt_on_human: bool = False
    purpose: str = "agent_step"
    options: tuple[str, ...] = ()

    def gen_config(self) -> GenConfig:
        """The :class:`GenConfig` for every request."""
        return GenConfig(reasoning_effort=self.reasoning_effort, max_completion_tokens=self.max_completion_tokens)


@dataclass
class EpisodeOutcome:
    """Result of :meth:`Agent.run`.

    ``state``: ``FINISHED`` | ``CANCELLED`` | ``FAILED``; ``outcome``: ``answer`` | ``no_answer`` | ``cancelled``
    | ``failed`` | ``budget_refused`` (engine ``run_finished``); ``requests``: model requests dispatched (one per
    reply, the unit of ``max_requests``; transport retries not included); ``attempts``:
    charged attempts, retries included; ``turns``: model replies received; ``images``: distinct images sent;
    ``actions``: agent actions the engine ran (``Engine.agent_actions``; batch ``not_run`` entries excluded);
    ``usage``: summed provider token counts; ``protocol_errors``: every error observation caused by a model reply
    ``{observation_id, code, message}``; ``infra``: ``api_failure`` / ``cancelled`` when the run ended on an LLM
    transport failure or an unexpected cancel (an infrastructure failure, not the model's), else None;
    ``infra_attempts`` / ``wait_s``: attempts without a completion that were refunded and the seconds spent waiting
    out outages (patient mode; 0 otherwise).
    """

    state: str
    outcome: str
    reason: str
    run_id: str
    run_dir: str
    answer_path: str | None
    requests: int
    turns: int
    images: int
    usage: dict[str, int] = field(default_factory=dict)
    protocol_errors: list[dict[str, Any]] = field(default_factory=list)
    actions: int = 0
    attempts: int = 0
    infra: str | None = None
    infra_attempts: int = 0
    wait_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """JSON form."""
        return dict(self.__dict__)


#: Prompt option flag of the composite first view.
COMPOSITE_OPTION = "composite_first_view"


def prompt_options(engine: Any, extra: Sequence[str] = ()) -> tuple[str, ...]:
    """Template option flags of a run: the registry's ``prompt_options`` (Mask3D conditions), plus
    :data:`COMPOSITE_OPTION` when the engine's ``first_view`` is a composite layout, ``ego_pose`` when the engine has
    an observer pose, ``batch`` when the engine's ``max_batch`` is above 1, then
    ``extra`` (e.g. ``PromptConfig.options``), without duplicates."""
    opts = tuple(getattr(engine.tools, "prompt_options", ()) or ())
    if getattr(engine, "first_view", "default") != "default":
        opts += (COMPOSITE_OPTION,)
    if getattr(engine, "ego_pose", None) is not None:
        opts += (EGO_POSE_OPTION,)
    if int(getattr(engine, "max_batch", 1) or 1) > 1:
        opts += (BATCH_OPTION,)
    policy = getattr(engine, "image_policy", None)   # cap wording only for a capped run
    if getattr(policy, "max_per_obs", None) is not None or getattr(engine, "max_batch_images", None) is not None:
        opts += (IMAGE_LIMITS_OPTION,)
    return tuple(dict.fromkeys(opts + tuple(extra)))


def _sum(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = out.get(k, 0) + int(v)
    return out


class Agent:
    """Drives one engine run with one LLM (``LLMClient``, ``MockLLM`` or ``ScriptedReplayLLM``; same interface).

    Installs ``engine.budget_hook``. The system prompt is built for the engine's ``track``/``edit`` from the
    engine's tool registry. Thread safety: :meth:`run`/:meth:`step` run on one thread; :meth:`cancel`,
    :meth:`request_pause`, :meth:`resume` and :meth:`inject_human` may be called from others (GUI, CLI).
    """

    def __init__(self, engine: Any, llm: Any, prompt_cfg: PromptConfig | None = None,
                 retention: ImageRetention | None = None) -> None:
        self.engine = engine
        self.llm = llm
        self.cfg = prompt_cfg or PromptConfig()
        self.retention = retention or ImageRetention()
        extra = tuple(self.cfg.options)
        if self.retention.keep_last is not None:  # eviction on: the prompt explains evicted-image notes
            extra += (IMAGE_LIMITS_OPTION,)
        self.prompt_options = prompt_options(engine, extra)
        self.max_batch = int(getattr(engine, "max_batch", 1) or 1)
        self.system_prompt = build_system_prompt(engine.tools, engine.track, engine.edit, self.prompt_options,
                                                 max_batch=self.max_batch)
        self.prompt_tokens_est = estimate_tokens(self.system_prompt)
        self.conv = Conversation(self.system_prompt, self.retention)
        self.max_requests = 10
        self.hard_max_requests = 10   # hidden ceiling; = max_requests unless raised
        self.max_images: int | None = None   # None: no per-run image cap (section 28.1)
        self.requests = 0          # model requests dispatched (one per reply; retries not counted)
        self.attempts = 0          # attempts dispatched and charged (retries included)
        self.infra_attempts = 0    # attempts without a completion, refunded (patient mode)
        self.wait_s = 0.0          # seconds spent waiting out outages (patient mode)
        self.turns = 0             # replies received
        self.infra: str | None = None  # api_failure / cancelled when the run ended on an infra failure
        self.usage: dict[str, int] = {}
        self.protocol_errors: list[dict[str, Any]] = []
        self._sent_images: set[str] = set()
        self._invalid_in_row = 0
        self._last_budget: WireBudget | None = None
        self._started = False
        self._cv = threading.Condition()
        self._pause_flag = False
        self._cancelled = threading.Event()
        self._llm_token: CancelToken | None = None
        self._llm_idle = threading.Event()
        self._llm_idle.set()
        self._step_thread: threading.Thread | None = None
        self._human_interrupt = False
        engine.budget_hook = self._budget_hook

    # ------------------------------------------------------------------------------------------------ budget
    def hard_requests_left(self) -> int:
        """Model responses still allowed under the hidden ceiling ``hard_max_requests``, including the next one:
        min(own count, ledger, whose per-run limit is the ceiling)."""
        own = self.hard_max_requests - self.requests
        try:
            led = self.llm.budget_status(self.engine.run_id).requests_left
        except Exception:  # noqa: BLE001  (a ledger read failure must not crash observation building)
            led = own
        return min(own, led)

    def requests_left(self) -> int:
        """Model-visible responses left, including the next one: the normal budget ``max_requests`` minus requests
        used, capped by :meth:`hard_requests_left` (0 or less past the normal budget under a soft cap)."""
        return min(self.max_requests - self.requests, self.hard_requests_left())

    def over_budget(self) -> bool:
        """Past the model-visible budget while the hidden ceiling still allows replies (section 28.2)."""
        return self.hard_max_requests > self.max_requests and self.requests_left() <= 0 < self.hard_requests_left()

    def _llm_budget_exhausted(self, error: str = "") -> str | None:
        """``"llm session budget exhausted"`` / ``"llm day budget exhausted"`` when the ``pcharness.llm`` session or
        day budget is what refuses, else None (the
        run's own request budget, or another refusal). ``error``: the refusal text of a ``budget_exhausted``
        response (its prefix names the budget); without it the ledger status decides, and only while the run's
        own request budget still has room."""
        if error.startswith("session request budget exhausted"):
            return "llm session budget exhausted"
        if error.startswith("daily request budget exhausted"):
            return "llm day budget exhausted"
        if error or self.hard_max_requests - self.requests <= 0:
            return None
        try:
            st = self.llm.budget_status(self.engine.run_id)
        except Exception:  # noqa: BLE001
            return None
        if st.session_left <= 0:
            return "llm session budget exhausted"
        if st.day_left <= 0:
            return "llm day budget exhausted"
        return None

    def images_left(self) -> int | None:
        """Distinct images that may still be sent: the run budget minus images already in the conversation
        (sent or about to be sent); None when neither the run nor the ledger budget caps images (the default)."""
        pending = self.conv.image_hashes() | self._sent_images
        own = None if self.max_images is None else self.max_images - len(pending)
        try:
            st = self.llm.budget_status(self.engine.run_id)
            led = None if st.images_left is None else st.images_left - len(self.conv.image_hashes()
                                                                            - self._sent_images)
        except Exception:  # noqa: BLE001
            led = own
        caps = [x for x in (own, led) if x is not None]
        return max(0, min(caps)) if caps else None

    def wire_budget(self) -> WireBudget:
        """The observation ``budget`` block: ``requests_left`` is the
        model-visible count (0 past the normal budget), ``must_finalize`` only at the hidden ceiling (= the normal
        budget unless ``hard_max_requests`` raises it)."""
        left = max(0, self.requests_left())
        must = self.hard_requests_left() == 1
        warn = None
        if must:
            warn = "FINALIZATION_RESERVE"
        elif 1 <= left <= self.cfg.low_budget_at:
            warn = "LOW_BUDGET"
        return WireBudget(requests_left=left, images_left=self.images_left(), must_finalize=must, warn=warn)

    def over_budget_note(self) -> str:
        """The harness note on every observation past the normal budget."""
        return (f"Over the normal budget of {self.max_requests} replies: finish quickly and send answer.final as soon "
                f"as you can.")

    def _budget_hook(self, engine: Any) -> WireBudget:
        return self.wire_budget()

    # ------------------------------------------------------------------------------------------------ controls
    def request_pause(self) -> None:
        """Pause after the current step (the engine becomes PAUSED at the step boundary)."""
        with self._cv:
            self._pause_flag = True
            self._cv.notify_all()

    def resume(self) -> None:
        """Withdraw a pending pause or resume a paused run."""
        with self._cv:
            self._pause_flag = False
            if self.engine.state in (S.PAUSED, S.PAUSE_REQUESTED):
                self.engine.resume()
            self._cv.notify_all()

    def cancel(self, wait_s: float = 5.0) -> None:
        """Cancel the in-flight request (its late text is discarded) and the engine run.

        With a request in flight, the step thread records the cancelled response and then cancels the engine run
        (so ``run_finished`` stays the last event); if it has not done so within ``wait_s`` seconds, the engine
        run is cancelled from here."""
        self._cancelled.set()
        with self._cv:
            self._cv.notify_all()
        tok = self._llm_token
        if tok is not None:
            tok.cancel()
            if threading.current_thread() is not self._step_thread:
                self._llm_idle.wait(wait_s)
        if not self.done:
            self.engine.request_cancel()

    def inject_human(self, text: str, hint: Any = None) -> dict[str, Any]:
        """Queue human input for the next observation. With ``interrupt_on_human`` and a request in flight, that
        request is cancelled and resent with the message appended (costs one request)."""
        entry = self.engine.inject_human(text, hint)
        tok = self._llm_token
        if self.cfg.interrupt_on_human and tok is not None:
            self._human_interrupt = True
            tok.cancel()
        return entry

    @property
    def done(self) -> bool:
        """True once the engine run is in a terminal state."""
        return self.engine.state in TERMINAL

    def _wait_while_paused(self) -> None:
        with self._cv:
            if self._pause_flag and self.engine.state == S.RUNNING:
                self._pause_flag = False
                self.engine.request_pause()
            while self.engine.state in (S.PAUSED, S.PAUSE_REQUESTED) and not self._cancelled.is_set():
                self._cv.wait(0.05)

    # ------------------------------------------------------------------------------------------------ episode
    def start(self, task: str, max_requests: int = 10, *, max_images: int | None = None,
              initial_views: Sequence[dict[str, Any]] | None = DEFAULT_INITIAL_VIEWS,
              hard_max_requests: int | None = None) -> Any:
        """Set the run budget, issue ``o:0`` (scene card + the first initial view) and execute further initial
        views as script actions (``init:2`` ...). Builds the first user message. Returns the last observation.

        ``max_images`` None: no per-run image cap. ``hard_max_requests``: the hidden
        ceiling of a soft request cap (section 28.2; None or below ``max_requests``: = ``max_requests``, the hard
        cap as before). The model sees ``max_requests`` counting down; past it, observations carry
        ``requests_left: 0`` and :meth:`over_budget_note`, and ``must_finalize`` comes only at the ceiling.

        With a composite ``engine.first_view``, ``o:0`` carries the composite image and the further initial
        views are not run (the composite replaces them; the first view stays the fallback, and the cutaway is on)."""
        if self._started:
            raise RuntimeError("Agent.start was already called")
        self._started = True
        if max_requests < 0 or (max_images is not None and max_images < 0):
            raise ValueError("budgets must be >= 0")
        self.max_requests = int(max_requests)
        self.max_images = None if max_images is None else int(max_images)
        self.hard_max_requests = max(self.max_requests, int(hard_max_requests or 0))
        eng = self.engine
        try:
            b = self.llm.budget_for(eng.run_id)
            self.llm.set_run_budget(eng.run_id, replace(b, max_requests_per_run=self.hard_max_requests,
                                                        max_images_per_run=self.max_images))
        except AttributeError:  # pragma: no cover (every pcharness.llm backend has these)
            pass
        if self.done or self._cancelled.is_set():  # cancelled before the run started
            return None
        views = [dict(v) for v in (initial_views or [])]
        for i, v in enumerate(views):
            cut = v.pop("cutaway", None)
            if cut is None:
                continue
            if i != 0 or cut != "auto":
                raise ValueError("initial_views: only the first view may carry cutaway, and only 'auto' "
                                 f"(got {cut!r} on view {i + 1})")
            eng.initial_cutaway = True  # crop to the extent + cutaway auto before o:0
        if views:
            eng.initial_view = {"tool": "view.preset", "args": dict(views[0])}
        composite = getattr(eng, "first_view", "default") != "default"
        obs = eng.initial_observation(task)
        self.conv.add_user([observation_block(obs, eng)], task=task_text(task, self.max_batch))
        for i, v in enumerate([] if composite else views[1:], 2):
            if eng.state != S.RUNNING:
                break
            obs = eng.execute({"protocol": "pch/1", "action_id": f"init:{i}", "observation_id":
                               str(eng.latest_observation), "tool": "view.preset", "args": dict(v)}, actor="script")
            self.conv.add_user([observation_block(obs, eng)])  # same user turn (images counted as pending)
        self._last_budget = obs.budget
        log.info("agent start run=%s track=%s edit=%s prompt~%d tokens max_requests=%d (hard %d) max_images=%s",
                 eng.run_id, eng.track, eng.edit, self.prompt_tokens_est, self.max_requests, self.hard_max_requests,
                 self.max_images)
        return obs

    def step(self) -> bool:
        """One request -> one reply (one action or a batch) -> one observation. Returns True while the run
        continues."""
        eng = self.engine
        if not self._started:
            raise RuntimeError("call Agent.start first")
        self._wait_while_paused()
        if self.done or self._cancelled.is_set():
            return False
        if self.hard_requests_left() <= 0:
            why = self._llm_budget_exhausted()
            if why is not None:  # the pcharness.llm session/day budget, not the run's
                eng.finish("budget_refused", why)
            else:
                eng.finish("no_answer", "request budget exhausted")
            return False
        must_finalize = bool(self._last_budget and self._last_budget.must_finalize)
        msgs = self.conv.messages()
        guard = len(self.conv.guard_evicted)
        if guard != getattr(eng, "images_evicted_provider_guard", 0):
            log.warning("run %s: provider guard evicted %d image(s) so far (more than %d images in one request)",
                        eng.run_id, guard, self.retention.max_per_request)
            eng.images_evicted_provider_guard = guard
        n_images = sum(len(m.images()) for m in msgs)
        n_evicted = sum(len(b.images) for b in self.conv.blocks()) - n_images
        chars = sum(len(m.text()) for m in msgs)
        eng.emit(EventType.LLM_REQUEST, {
            "purpose": self.cfg.purpose, "observation_id": str(eng.latest_observation), "n_messages": len(msgs),
            "images": n_images, "images_evicted": n_evicted, "requests_left": self.requests_left(),
            "must_finalize": must_finalize, "text_chars": chars, "est_text_tokens": math.ceil(chars / 3.5),
            "reasoning_effort": self.cfg.reasoning_effort, "max_completion_tokens": self.cfg.max_completion_tokens})
        token = CancelToken()
        self._step_thread = threading.current_thread()
        self._llm_idle.clear()
        self._llm_token = token
        try:
            if self._cancelled.is_set():
                token.cancel()
            try:
                resp = self.llm.complete(msgs, self.cfg.gen_config(), purpose=self.cfg.purpose, run_id=eng.run_id,
                                         cancel_token=token)
            finally:
                self._llm_token = None
            if resp.attempts > 0:
                self._sent_images |= {p.sha256 for m in msgs for p in m.images()}
            self.requests += 1 if resp.attempts > 0 else 0
            infra = int(getattr(resp, "infra_attempts", 0) or 0)
            self.attempts += resp.attempts - infra
            self.infra_attempts += infra
            self.wait_s += float(getattr(resp, "wait_s", 0.0) or 0.0)
            self.usage = _sum(self.usage, resp.usage)
            eng.emit(EventType.LLM_RESPONSE, resp.to_event_payload())
            eng.emit(EventType.BUDGET, {"requests_used": self.requests, "requests_left": self.requests_left(),
                                        "images_sent": len(self._sent_images), "images_left": self.images_left(),
                                        "turns": self.turns + (resp.status in ("success", "truncated", "refusal"))})
            if self._cancelled.is_set() or self.done:
                if resp.text is not None:
                    eng.emit(EventType.WARNING, {"code": "LATE_RESPONSE_DISCARDED", "message":
                                                 "the run was cancelled or ended while the request was in flight; "
                                                 "reply not executed"})
                if not self.done:
                    eng.request_cancel()
                return False
        finally:
            self._llm_idle.set()
        interrupted, self._human_interrupt = self._human_interrupt, False
        if resp.status == "cancelled":
            if interrupted:
                obs = eng.unsolicited_observation()
                self._last_budget = obs.budget
                self.conv.add_user([observation_block(obs, eng, ["a human message arrived; your interrupted "
                                                                 "request was discarded"])])
                return not self.done
            self.infra = "cancelled"
            eng.fail(f"LLM request cancelled unexpectedly: {resp.error}")
            return False
        if resp.status == "budget_exhausted":
            err = resp.error or ""
            why = self._llm_budget_exhausted(err)
            if why is not None:
                eng.finish("budget_refused", why)
            elif err.startswith("run request budget exhausted"):
                eng.finish("no_answer", "request budget exhausted")
            else:
                eng.finish("no_answer", "budget refused" if self.turns == 0 else f"LLM budget exhausted: {err}")
            return False
        if resp.status not in ("success", "truncated", "refusal"):
            self.infra = "api_failure" if resp.status == "api_failure" else self.infra
            eng.fail(f"LLM {resp.status}: {resp.error}")
            return False
        self.turns += 1
        text = resp.text or ""
        self.conv.add_assistant(text)
        # a pause requested on the engine directly while the request was in flight holds the action
        while eng.state in (S.PAUSED, S.PAUSE_REQUESTED) and not self._cancelled.is_set():
            with self._cv:
                self._cv.wait(0.05)
        if self.done or self._cancelled.is_set():
            eng.emit(EventType.WARNING, {"code": "LATE_RESPONSE_DISCARDED",
                                         "message": "the run ended while paused; reply not executed"})
            if not self.done:
                eng.request_cancel()
            return False
        notes = []
        if resp.status == "truncated":
            eng.emit(EventType.WARNING, {"code": "LLM_TRUNCATED", "finish_reason": resp.finish_reason,
                                         "message": "reply cut off at max_completion_tokens; executed as-is"})
            what = "one short JSON object" if self.max_batch <= 1 else \
                f"fewer, shorter JSON action objects (at most {self.max_batch}, one per line)"
            notes.append(f"your previous reply was cut off (finish_reason={resp.finish_reason}) and was not "
                         f"repaired; reply with {what}")
        elif resp.status == "refusal":
            eng.emit(EventType.WARNING, {"code": "LLM_REFUSAL", "finish_reason": resp.finish_reason,
                                         "message": "the provider reported a refusal; text executed as-is"})
        if must_finalize and not self._is_final(text):
            final = self._final_in(text)
            if final is not None:  # last allowed reply: run its answer.final alone, drop the other actions
                eng.emit(EventType.WARNING, {"code": "FINAL_EXTRACTED",
                                             "message": "must_finalize: ran the reply's answer.final alone; its other "
                                                        "actions were not run"})
                text = final
        if must_finalize and not self._is_final(text):
            eng.emit(EventType.ACTION_PROPOSED, {"actor": "agent", "raw": text, "tool": self._tool_of(text)},
                     self._action_id_of(text))
            eng.emit(EventType.ACTION_REJECTED, {"stage": "budget", "code": ErrorCode.BUDGET_EXHAUSTED.value,
                                                 "message": "must_finalize was set and the reply was not answer.final"},
                     self._action_id_of(text))
            self.protocol_errors.append({"observation_id": str(eng.latest_observation), "code": "BUDGET_EXHAUSTED",
                                         "message": "reply under must_finalize was not answer.final"})
            eng.finish("no_answer", "FINALIZATION_RESERVE: the last reply was not answer.final")
            return False
        obs = eng.execute(text, actor="agent")
        if obs.status == "error" and obs.error is not None:
            code = obs.error.code.value
            self.protocol_errors.append({"observation_id": str(obs.observation_id), "code": code,
                                         "message": obs.error.message})
            self._invalid_in_row = self._invalid_in_row + 1 if code in INVALID_OUTPUT_CODES else 0
        else:
            self._invalid_in_row = 0
        self._last_budget = obs.budget
        if self.over_budget():  # replies past the normal budget, up to the ceiling (section 28.2)
            notes.append(self.over_budget_note())
        self.conv.add_user([observation_block(obs, eng, notes)])
        if self._invalid_in_row >= self.cfg.max_invalid_in_row and eng.state == S.RUNNING:
            eng.finish("no_answer", f"REPEATED_FAILURE: {self._invalid_in_row} consecutive invalid replies")
        return not self.done

    def run(self, task: str, max_requests: int = 10, *, max_images: int | None = None,
            initial_views: Sequence[dict[str, Any]] | None = DEFAULT_INITIAL_VIEWS,
            on_interrupt: Callable[["Agent"], bool] | None = None,
            hard_max_requests: int | None = None) -> EpisodeOutcome:
        """Run one episode to a terminal state (:meth:`start` for the budgets). ``on_interrupt(agent)`` is called on
        Ctrl-C and returns True to cancel (default) or False to continue with a fresh request."""
        self.start(task, max_requests, max_images=max_images, initial_views=initial_views,
                   hard_max_requests=hard_max_requests)
        while True:
            try:
                if not self.step():
                    break
            except KeyboardInterrupt:
                if on_interrupt is None or on_interrupt(self):
                    self.cancel()
                    break
        if not self.done:
            self.engine.finish("no_answer", "agent loop ended")
        return self.outcome()

    def outcome(self) -> EpisodeOutcome:
        """The episode result so far (final once :attr:`done`)."""
        eng = self.engine
        o = dict(eng.outcome or {})
        return EpisodeOutcome(state=eng.state.value, outcome=o.get("outcome", "running"), reason=o.get("reason", ""),
                              run_id=eng.run_id, run_dir=str(eng.run_dir), answer_path=o.get("answer_path"),
                              requests=self.requests, turns=self.turns, images=len(self._sent_images),
                              usage=dict(self.usage), protocol_errors=list(self.protocol_errors),
                              actions=int(getattr(eng, "agent_actions", 0)), attempts=self.attempts,
                              infra=self.infra, infra_attempts=self.infra_attempts, wait_s=round(self.wait_s, 3))

    # ------------------------------------------------------------------------------------------------ helpers
    def _parsed_all(self, text: str) -> list[Any]:
        """The reply's envelopes (batch-aware, ``parse_reply``), or [] when it does not parse."""
        try:
            return list(parse_reply(text, self.max_batch))
        except ProtocolError:
            return []
        except Exception:  # noqa: BLE001
            return []

    def _parsed(self, text: str) -> Any:
        envs = self._parsed_all(text)
        return envs[0] if len(envs) == 1 else None

    def _is_final(self, text: str) -> bool:
        """Whether the reply is a single ``answer.final`` once exact duplicates are collapsed (the engine runs
        such a reply)."""
        envs = self._parsed_all(text)
        unique = [e for e, d in zip(envs, duplicate_of(envs)) if d is None]
        return len(unique) == 1 and unique[0].tool == "answer.final"

    def _final_in(self, text: str) -> str | None:
        """The JSON text of the reply's (first) ``answer.final`` when the reply is a valid batch holding one, else None."""
        for env in self._parsed_all(text):
            if env.tool == "answer.final":
                return env.to_json()
        return None

    def _tool_of(self, text: str) -> str | None:
        env = self._parsed(text)
        return env.tool if env is not None else None

    def _action_id_of(self, text: str) -> str | None:
        env = self._parsed(text)
        return env.action_id if env is not None else None


__all__ = ["Agent", "COMPOSITE_OPTION", "DEFAULT_INITIAL_VIEWS", "EpisodeOutcome", "INVALID_OUTPUT_CODES", "PromptConfig", "prompt_options"]
