"""MockLLM / ScriptedReplayLLM specifics, ledger internals, request hashing."""

import json
import threading
import time

from pcharness.llm import (Budget, CancelToken, GenConfig, ImagePart, LLMResponse, Message, MockLLM, MockReply,
                           ScriptedReplayLLM, TextPart, request_hash)
from pcharness.llm.ledger import Ledger


def test_mock_retryable_then_success_is_charged_twice():
    llm = MockLLM([MockReply(kind="retryable", http_status=503), "ok"])
    r = llm.complete([Message("user", "x")], run_id="r")
    assert (r.status, r.text, r.attempts) == ("success", "ok", 2)
    st = llm.budget_status("r")  # one request of the run, two charged attempts
    assert st.requests_used == 1 and st.attempts_used == 2 and len(llm.requests) == 2


def test_mock_statuses_and_exhaustion():
    llm = MockLLM([MockReply("cut", status="truncated"), MockReply(kind="fatal")])
    r = llm.complete([Message("user", "x")], run_id="r")
    assert r.status == "truncated" and r.finish_reason == "length"
    assert llm.complete([Message("user", "y")], run_id="r").status == "api_failure"
    r = llm.complete([Message("user", "z")], run_id="r")
    assert r.status == "api_failure" and "exhausted" in r.error


def test_mock_callable_script_sees_messages():
    llm = MockLLM(lambda msgs: "echo:" + msgs[-1].text())
    assert llm.complete([Message("user", "abc")], run_id="r").text == "echo:abc"
    assert llm.gens[0] == GenConfig()


def test_mock_cancel_in_flight_discards_text():
    llm = MockLLM([MockReply("SHOULD NOT APPEAR", delay_s=5.0), "next"])
    tok = CancelToken()
    threading.Timer(0.1, tok.cancel).start()
    t0 = time.monotonic()
    r = llm.complete([Message("user", "x")], run_id="r", cancel_token=tok)
    assert time.monotonic() - t0 < 2
    assert r.status == "cancelled" and r.text is None and r.attempts == 1
    assert llm.budget_status("r").requests_used == 1
    assert llm.complete([Message("user", "x")], run_id="r").text == "next"


def test_mock_with_persistent_ledger(run_dir):
    p = run_dir / "led.jsonl"
    MockLLM(["a"], ledger_path=p, session_id="s").complete([Message("user", "x")], run_id="r")
    llm2 = MockLLM(["b"], ledger_path=p, session_id="s", budget=Budget(max_requests_per_session=1))
    assert llm2.complete([Message("user", "y")], run_id="r2").status == "budget_exhausted"


def _events(run_dir, payloads):
    lines = [{"seq": i + 1, "run_id": "x", "t": 0.0, "type": "llm_response", "action_id": None, "payload": p}
             for i, p in enumerate(payloads)]
    lines.insert(0, {"seq": 0, "run_id": "x", "t": 0.0, "type": "run_started", "action_id": None, "payload": {}})
    (run_dir / "events.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")


def test_replay_skips_uncommitted_entries_and_keeps_metadata(run_dir):
    mk = lambda s, t: LLMResponse(s, t, {"total_tokens": 5}, 0.1, 1, "0" * 64, "stop", model="gpt-x"). \
        to_event_payload()
    _events(run_dir, [mk("success", "one"), mk("cancelled", None), mk("budget_exhausted", None),
                      mk("truncated", "two")])
    llm = ScriptedReplayLLM(run_dir)
    assert llm.model == "gpt-x"
    r1 = llm.complete([Message("user", "a")], run_id="r")
    r2 = llm.complete([Message("user", "b")], run_id="r")
    assert (r1.text, r1.usage, r2.status, r2.text) == ("one", {"total_tokens": 5}, "truncated", "two")


def test_replay_strict_detects_divergence(run_dir):
    m = [Message("user", "expected")]
    h = request_hash("gpt-x", m, GenConfig(), "high")
    _events(run_dir, [LLMResponse("success", "ok", {}, 0.1, 1, h, "stop", model="gpt-x").to_event_payload()] * 2)
    llm = ScriptedReplayLLM(run_dir, strict=True)
    assert llm.complete(m, run_id="r").text == "ok"
    r = llm.complete([Message("user", "different")], run_id="r")
    assert r.status == "api_failure" and "diverged" in r.error


def test_request_hash_properties():
    g = GenConfig()
    base = [Message("user", [TextPart("t"), ImagePart(b"img1")])]
    h = request_hash("m", base, g)
    assert h == request_hash("m", [Message("user", [TextPart("t"), ImagePart(b"img1")])], g)
    assert h != request_hash("m", [Message("user", [TextPart("t"), ImagePart(b"img2")])], g)
    assert h != request_hash("m", base, GenConfig(reasoning_effort="high"))
    assert h != request_hash("m2", base, g)


def test_ledger_incremental_scan_ignores_partial_and_corrupt_lines(run_dir):
    p = run_dir / "l.jsonl"
    rec = {"event": "dispatch", "day": "2026-11-11", "session_id": "s", "run_id": "r", "ts": 1.0, "images_new": 0}
    p.write_text(json.dumps(rec) + "\nnot json\n" + json.dumps(rec)[:10])
    led = Ledger(p)
    with led.transaction():
        assert led.counts.runs["r"].requests == 1
    with open(p, "a") as f:
        f.write(json.dumps(rec)[10:] + "\n")
    with led.transaction():
        assert led.counts.runs["r"].requests == 2 and led.counts.day["2026-11-11"] == 2
