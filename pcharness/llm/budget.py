"""Budget limits and their dispatch-time check.

A request is checked *before* it is sent, under the ledger lock, and the charge (a ``dispatch`` ledger
record) is written in the same critical section, so concurrent processes cannot overspend.

Accounting rules:

- every attempt is charged, retries included, to the session, day and experiment counts; a timeout or cancel after
  sending is charged;
- the per-run request limit counts model requests (the first attempt of each); the retries of a request (5xx,
  timeouts, 429, a transient HTTP 400 per the route's ``transient_400_markers``) never consume it;
- cache hits are not charged;
- per-run images count **distinct** images (by sha256) the first time they are sent in the run, so re-sending a
  retained image in later turns does not consume image budget;
- per-run wall time is measured from the run's first dispatched attempt (or :meth:`LLMClient.begin_run`), minus
  the time spent waiting out outages under a patient wait policy;
- under a patient wait policy (the eval runners) attempts that bring no completion are refunded: they cost nothing and
  are not charged to the experiment cap (ledger ``infra_attempt``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from .ledger import LedgerCounts


EXPERIMENT_SCOPE = "experiment"
"""An approved experiment (the eval runner's ``--confirm-calls N``): its session limit is the approved N, it has no day
limit, and its calls do not count toward the chat day limit. Everything else (``pch run/chat/gui``, consulting) is
``chat`` scope with the ``configs/llm.yaml`` session/day limits."""
NO_DAY_LIMIT = 10**9


@dataclass(frozen=True)
class Budget:
    """Spending limits. Per run: requests, distinct images, wall seconds (None = unlimited). Per session and per
    local calendar day: requests, read from the persistent ledger. ``max_concurrency``: global in-flight requests
    (file-lock semaphore; also capped by the route's ``max_concurrency``). ``slot_wait_s``: how long to wait for a
    concurrency slot before giving up with ``api_failure`` (uncharged)."""

    max_requests_per_run: int = 10
    max_images_per_run: int | None = None   # None: no per-run image cap
    max_wall_s_per_run: float | None = 1800.0
    max_requests_per_session: int = 200
    max_requests_per_day: int = 400
    max_concurrency: int = 1
    slot_wait_s: float = 600.0
    scope: str = "chat"   # "chat" or "experiment" (see EXPERIMENT_SCOPE)

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None, **overrides: Any) -> "Budget":
        """Build from the ``budget`` section of ``configs/llm.yaml`` (``max_calls_per_session``,
        ``max_calls_per_day``, ``max_concurrency``) plus keyword overrides."""
        cfg = cfg or {}
        b = cls()
        if "max_calls_per_session" in cfg:
            b = replace(b, max_requests_per_session=int(cfg["max_calls_per_session"]))
        if "max_calls_per_day" in cfg:
            b = replace(b, max_requests_per_day=int(cfg["max_calls_per_day"]))
        if "max_concurrency" in cfg:
            b = replace(b, max_concurrency=int(cfg["max_concurrency"]))
        return replace(b, **overrides)


@dataclass(frozen=True)
class BudgetStatus:
    """Remaining budget for one run as of now. ``requests_left`` is the minimum over run, session and day.
    ``requests_used``: model requests of the run (first attempts); ``attempts_used``: charged attempts of the run,
    retries included."""

    run_id: str
    requests_used: int
    requests_left: int
    images_used: int
    images_left: int | None   # None: no per-run image cap
    wall_s_left: float | None
    session_left: int
    day_left: int
    attempts_used: int = 0

    def to_wire(self, low_budget_at: int | None = 3):
        """The ``pch/1`` observation ``budget`` block (``pcharness.contracts.Budget``). ``requests_left`` counts the
        next response; ``must_finalize`` when it is 1; ``warn = "LOW_BUDGET"`` at or below ``low_budget_at``."""
        from pcharness.contracts import Budget as WireBudget

        warn = "LOW_BUDGET" if low_budget_at is not None and 1 < self.requests_left <= low_budget_at else None
        return WireBudget(requests_left=max(0, self.requests_left),
                          images_left=None if self.images_left is None else max(0, self.images_left),
                          must_finalize=self.requests_left == 1, warn=warn)


def compute_status(budget: Budget, counts: LedgerCounts, run_id: str, session_id: str, day: str, now: float,
                   run_start: float | None, paused_s: float = 0.0) -> BudgetStatus:
    """Remaining budget from ledger aggregates. ``run_start`` overrides the run's first dispatch time if earlier.
    ``paused_s``: seconds of the run spent waiting out outages (patient mode), not counted against its wall time."""
    rc = counts.runs.get(run_id)
    req_used = rc.requests if rc else 0
    img_used = rc.images if rc else 0
    starts = [t for t in (run_start, rc.first_ts if rc else None) if t is not None]
    wall_left = None
    if budget.max_wall_s_per_run is not None:
        wall_left = budget.max_wall_s_per_run - (now - min(starts) - paused_s) if starts \
            else budget.max_wall_s_per_run
    session_left = budget.max_requests_per_session - counts.session.get(session_id, 0)
    day_used = 0 if budget.scope == EXPERIMENT_SCOPE else counts.day.get(day, 0)
    day_left = budget.max_requests_per_day - day_used
    req_left = min(budget.max_requests_per_run - req_used, session_left, day_left)
    img_left = None if budget.max_images_per_run is None else budget.max_images_per_run - img_used
    return BudgetStatus(run_id, req_used, req_left, img_used, img_left, wall_left,
                        session_left, day_left, rc.attempts if rc else 0)


def refusal_reason(budget: Budget, status: BudgetStatus, new_images: int, retry: bool = False) -> str | None:
    """Why the next attempt must not be sent (None = allowed). ``new_images`` = images not yet charged in the run.
    ``retry``: the attempt retries a request already counted against the run (the per-run request limit does not
    apply to it; session, day, image and wall limits do)."""
    if not retry and status.requests_used >= budget.max_requests_per_run:
        return f"run request budget exhausted ({budget.max_requests_per_run})"
    if status.session_left <= 0:
        return f"session request budget exhausted ({budget.max_requests_per_session})"
    if status.day_left <= 0:
        return f"daily request budget exhausted ({budget.max_requests_per_day})"
    if status.images_left is not None and new_images > status.images_left:
        return f"run image budget exhausted ({status.images_used}+{new_images} > {budget.max_images_per_run})"
    if status.wall_s_left is not None and status.wall_s_left <= 0:
        return f"run wall-time budget exhausted ({budget.max_wall_s_per_run} s)"
    return None
