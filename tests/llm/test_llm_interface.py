"""LLMClient, MockLLM and ScriptedReplayLLM pass the same interface tests."""

import json

import httpx
import pytest

from llm_fakes import FakeServer, completion_body
from pcharness.llm import (STATUSES, Budget, CancelToken, GenConfig, LLMClient, LLMResponse, Message, MockLLM,
                           ScriptedReplayLLM, request_hash)

TEXTS = ["A1", "A2", "A3"]


def _client(run_dir, key, budget):
    srv = FakeServer([completion_body(t) for t in TEXTS])
    return LLMClient(base_url="https://llm.invalid/v1", model="m", route="test", api_key_file=key,
                     transport=httpx.MockTransport(srv), ledger_path=run_dir / "ledger.jsonl", budget=budget,
                     sleep=lambda s, t: False)


def _mock(run_dir, key, budget):
    return MockLLM(list(TEXTS), budget=budget, model="m")


def _replay(run_dir, key, budget):
    rd = run_dir / "recorded"
    rd.mkdir()
    lines = []
    for i, t in enumerate(TEXTS):
        lines.append({"seq": 2 * i + 1, "run_id": "x", "t": 0.0, "type": "llm_request", "action_id": None,
                      "payload": {}})
        lines.append({"seq": 2 * i + 2, "run_id": "x", "t": 0.0, "type": "llm_response", "action_id": None,
                      "payload": LLMResponse("success", t, {"total_tokens": 3}, 0.1, 1, "0" * 64, "stop",
                                             model="m").to_event_payload()})
    (rd / "events.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return ScriptedReplayLLM(rd, budget=budget)


FACTORIES = {"client": _client, "mock": _mock, "replay": _replay}


@pytest.fixture(params=sorted(FACTORIES))
def llm_factory(request, run_dir, fake_key_file):
    return lambda budget=None: FACTORIES[request.param](run_dir, fake_key_file, budget or Budget())


def test_sequence_and_fields(llm_factory):
    llm = llm_factory()
    m = [Message("user", "hello")]
    gen = GenConfig()
    r1 = llm.complete(m, gen, purpose="p", run_id="r", cancel_token=None)
    r2 = llm.complete([Message("user", "again")], gen, purpose="p", run_id="r", cancel_token=CancelToken())
    assert isinstance(r1, LLMResponse) and r1.status in STATUSES
    assert (r1.status, r1.text, r2.text) == ("success", "A1", "A2")
    assert r1.attempts == 1 and r1.cached is False and r1.latency_s >= 0
    assert r1.request_hash == request_hash(llm.model, m, gen, llm.image_detail)
    assert r1.usage and r1.finish_reason == "stop"
    assert llm.budget_status("r").requests_used == 2


def test_budget_exhaustion(llm_factory):
    llm = llm_factory(Budget(max_requests_per_run=2))
    for q in ("a", "b"):
        assert llm.complete([Message("user", q)], run_id="r").status == "success"
    r = llm.complete([Message("user", "c")], run_id="r")
    assert r.status == "budget_exhausted" and r.attempts == 0 and r.text is None
    w = llm.budget_status("r").to_wire()
    assert w.requests_left == 0 and not w.must_finalize


def test_cancelled_before_dispatch(llm_factory):
    llm = llm_factory()
    tok = CancelToken()
    tok.cancel()
    r = llm.complete([Message("user", "x")], run_id="r", cancel_token=tok)
    assert r.status == "cancelled" and r.attempts == 0
    assert llm.complete([Message("user", "x")], run_id="r").text == "A1"   # nothing consumed


def test_event_payload_roundtrip(llm_factory):
    r = llm_factory().complete([Message("user", "x")], run_id="r")
    p = json.loads(json.dumps(r.to_event_payload()))
    assert p["text"] == "A1" and p["status"] == "success" and p["request_hash"] == r.request_hash
