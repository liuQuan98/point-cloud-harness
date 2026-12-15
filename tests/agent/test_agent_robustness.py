"""Agent-loop edge cases, mock LLM only: a doubled ``answer.final`` under ``must_finalize`` is a final,
``FINAL_IN_BATCH`` does not count toward the invalid-reply streak, requests count replies (retries are attempts), API
failures are marked as infra."""

from __future__ import annotations

import pytest
from ag_helpers import FINAL, PICK, SAVE, TOP, events, fake_agent, observations

from pcharness.llm import MockReply

FINAL_EMPTY = ('answer.final {"answer":"x","grounding":[],"confidence":0.5,"limitations":"no object grounded '
               'in this mock"}')


@pytest.fixture(autouse=True)
def _no_live_client(monkeypatch):
    import pcharness.llm.client as client

    def boom(*a, **k):
        raise AssertionError("LLMClient must not be constructed in agent tests")
    monkeypatch.setattr(client.LLMClient, "__init__", boom)


def test_doubled_final_under_must_finalize_is_a_final(run_dir):
    pick = PICK.replace("r:3", "r:1")
    agent, _ = fake_agent(run_dir, [f"{pick} ;; {SAVE}", f"{FINAL} ;; {FINAL}"], max_batch=4)
    out = agent.run("t", max_requests=2)
    assert (out.outcome, out.turns, out.requests) == ("answer", 2, 2)
    b = observations(run_dir)[-1]["batch"]
    assert [e["status"] for e in b] == ["ok", "not_run"] and "duplicate" in b[1]["reason"]


def test_final_plus_other_action_under_must_finalize_runs_the_final(run_dir):
    """On the last allowed reply, a batch holding answer.final runs that final alone."""
    agent, _ = fake_agent(run_dir, [f"{TOP} ;; {FINAL_EMPTY}"], max_batch=4)
    out = agent.run("t", max_requests=1)
    assert out.outcome == "answer"
    assert any(e["type"] == "warning" and e["payload"].get("code") == "FINAL_EXTRACTED" for e in events(run_dir))


def test_final_in_batch_does_not_end_the_episode(run_dir):
    """FINAL_IN_BATCH is not an invalid reply (the other actions ran); the episode goes on."""
    agent, _ = fake_agent(run_dir, [f"{TOP} ;; {FINAL_EMPTY}", f"{PICK} ;; {FINAL_EMPTY}", FINAL_EMPTY], max_batch=4)
    out = agent.run("t", max_requests=6)
    assert [e["code"] for e in out.protocol_errors] == ["FINAL_IN_BATCH", "FINAL_IN_BATCH"]
    assert (out.outcome, out.turns) == ("answer", 3)


def test_retries_are_attempts_not_requests(run_dir):
    agent, llm = fake_agent(run_dir, [MockReply(kind="retryable", http_status=503), TOP, FINAL_EMPTY])
    llm.max_attempts = 3
    out = agent.run("t", max_requests=2)
    assert (out.outcome, out.requests, out.attempts, out.turns) == ("answer", 2, 3, 2)
    assert out.infra is None
    budgets = [o["budget"]["requests_left"] for o in observations(run_dir)]
    assert budgets[0] == 2 and budgets[-1] == 0          # the model-visible count counts replies


def test_api_failure_is_marked_infra(run_dir):
    agent, llm = fake_agent(run_dir, [MockReply(kind="retryable", http_status=502)] * 3)
    llm.max_attempts = 3
    out = agent.run("t", max_requests=4)
    assert (out.state, out.outcome, out.infra) == ("FAILED", "failed", "api_failure")
    assert out.requests == 1 and out.attempts == 3 and out.turns == 0


def test_truncation_note_is_batch_aware(run_dir):
    trunc = MockReply("{", status="truncated")
    agent, llm = fake_agent(run_dir, [trunc, FINAL_EMPTY], max_batch=4)
    agent.run("t", max_requests=4)
    note = llm.requests[1][-1].text()
    assert "at most 4, one per line" in note and "one short JSON object" not in note


# ------------------------------------------------------------------------------------------------ over-budget note
VIEWS = [f'view.preset {{"preset":"{p}"}}' for p in ("top", "front", "left", "right", "back", "oblique")]
NOTE = "Over the normal budget of 10 replies: finish quickly and send answer.final as soon as you can."


def _views(n: int) -> list[str]:
    return [VIEWS[i % len(VIEWS)] for i in range(n)]


def test_soft_cap_note_from_reply_11_and_answer_at_12(run_dir):
    agent, llm = fake_agent(run_dir, _views(11) + [FINAL_EMPTY])
    out = agent.run("t", max_requests=10, hard_max_requests=15)
    assert (out.outcome, out.turns, out.requests) == ("answer", 12, 12)
    assert NOTE not in llm.requests[9][-1].text()            # request 10: inside the normal budget
    assert NOTE in llm.requests[10][-1].text() and NOTE in llm.requests[11][-1].text()
    obs = observations(run_dir)
    by_reply = obs[len(obs) - 12:]                            # one observation per reply
    assert by_reply[8]["budget"] == {"requests_left": 1, "images_left": None, "must_finalize": False,
                                     "warn": "LOW_BUDGET"}      # after reply 9: the cap is soft
    b10 = by_reply[9]["budget"]
    assert b10["requests_left"] == 0 and not b10["must_finalize"] and b10["warn"] is None
    assert NOTE not in llm.requests[0][-1].text() and NOTE not in agent.system_prompt


def test_soft_cap_must_finalize_at_the_ceiling(run_dir):
    agent, llm = fake_agent(run_dir, _views(14) + [FINAL_EMPTY])
    out = agent.run("t", max_requests=10, hard_max_requests=15)
    assert (out.outcome, out.turns) == ("answer", 15)
    b = observations(run_dir)[-2]["budget"]                  # the observation the 15th reply answered
    assert b == {"requests_left": 0, "images_left": None, "must_finalize": True, "warn": "FINALIZATION_RESERVE"}


def test_soft_cap_non_final_at_the_ceiling_ends_no_answer(run_dir):
    agent, llm = fake_agent(run_dir, _views(16))
    out = agent.run("t", max_requests=10, hard_max_requests=15)
    assert out.outcome == "no_answer" and "FINALIZATION_RESERVE" in out.reason and out.turns == 15
    assert len(llm.requests) == 15


def test_without_a_hard_ceiling_the_cap_is_hard_as_before(run_dir):
    agent, llm = fake_agent(run_dir, _views(10))
    out = agent.run("t", max_requests=4)
    assert out.outcome == "no_answer" and out.turns == 4
    b = observations(run_dir)[-1]["budget"]
    assert b["requests_left"] == 1 and b["must_finalize"] and b["warn"] == "FINALIZATION_RESERVE"
    assert all("Over the normal budget" not in m[-1].text() for m in llm.requests)


def test_provider_guard_evicts_oldest_beyond_the_request_limit(run_dir):
    import json as _json

    from pcharness.agent import Agent, ImageRetention, PromptConfig

    a, llm = fake_agent(run_dir, _views(3) + [FINAL_EMPTY])
    agent = Agent(a.engine, llm, PromptConfig(), ImageRetention(keep_last=None, max_per_request=2))
    out = agent.run("t", max_requests=6)
    assert out.outcome == "answer"
    assert all(sum(len(m.images()) for m in req) <= 2 for req in llm.requests)
    n = len(agent.conv.guard_evicted)
    assert n >= 2 and agent.engine.images_evicted_provider_guard == n
    agent.engine.close()
    assert _json.loads((run_dir / "run.json").read_text())["images_evicted_provider_guard"] == n


def test_keep_all_images_with_retention_none(run_dir):
    from pcharness.agent import Agent, ImageRetention, PromptConfig

    a, llm = fake_agent(run_dir, _views(5) + [FINAL_EMPTY])
    agent = Agent(a.engine, llm, PromptConfig(), ImageRetention(keep_last=None))
    agent.run("t", max_requests=8)
    last = llm.requests[-1]
    assert sum(len(m.images()) for m in last) == sum(len(b.images) for b in agent.conv.blocks()) > 6
    assert "evicted:" not in "".join(m.text() for m in last[1:])   # no eviction caption in any user turn
