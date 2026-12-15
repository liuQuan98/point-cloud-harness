"""Approved-experiment budget scope: the cap is the approved N, there is no day limit, and experiment calls do not
count toward the chat day limit (chat keeps the configs/llm.yaml session/day limits)."""

from __future__ import annotations

from pcharness.agent.backends import run_budget
from pcharness.llm.budget import EXPERIMENT_SCOPE, Budget, compute_status, refusal_reason
from pcharness.llm.ledger import LedgerCounts

DAY = "2026-11-14"


def _counts(n_chat: int, n_exp: int, session: str = "s") -> LedgerCounts:
    c = LedgerCounts()
    for i in range(n_chat):
        c.apply({"event": "dispatch", "day": DAY, "session_id": "chat", "run_id": f"c{i}"})
    for i in range(n_exp):
        c.apply({"event": "dispatch", "day": DAY, "session_id": session, "run_id": f"e{i}",
                 "budget_scope": EXPERIMENT_SCOPE})
    return c


def test_experiment_calls_do_not_count_toward_chat_day():
    c = _counts(n_chat=10, n_exp=500)
    assert c.day[DAY] == 10 and c.day_experiment[DAY] == 500
    chat = Budget(max_requests_per_day=400)
    st = compute_status(chat, c, "new", "chat2", DAY, 0.0, None)
    assert st.day_left == 390 and refusal_reason(chat, st, 0) is None


def test_experiment_budget_caps_at_approved_calls_and_ignores_chat_day():
    b = run_budget(10, 12, {"max_calls_per_session": 200, "max_calls_per_day": 400}, experiment_calls=240)
    assert b.scope == EXPERIMENT_SCOPE and b.max_requests_per_session == 240
    full_chat_day = _counts(n_chat=400, n_exp=0)
    st = compute_status(b, full_chat_day, "e-new", "s", DAY, 0.0, None)
    assert refusal_reason(b, st, 0) is None
    spent = _counts(n_chat=0, n_exp=240)
    st = compute_status(b, spent, "e-new", "s", DAY, 0.0, None)
    assert refusal_reason(b, st, 0).startswith("session request budget exhausted (240)")


def test_chat_budget_unchanged_without_approval():
    b = run_budget(10, 12, {"max_calls_per_session": 200, "max_calls_per_day": 400})
    assert b.scope == "chat" and b.max_requests_per_session == 200 and b.max_requests_per_day == 400
