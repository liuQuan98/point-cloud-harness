"""LLMClient over httpx.MockTransport: body, statuses, retries, budgets, cache, cancel, key hygiene, concurrency."""

import base64
import logging
import threading
import time

import httpx
import pytest

from llm_fakes import FAKE_KEY, FakeServer, completion_body
from pcharness.llm import Budget, CancelToken, GenConfig, ImagePart, LLMClient, Message, RequestCache, TextPart
from pcharness.llm.client import DEFAULT_LEDGER, REPO_ROOT, resolve_repo_path

PNG_A = b"\x89PNG-fake-image-A"
PNG_B = b"\x89PNG-fake-image-B"
PNG_C = b"\x89PNG-fake-image-C"


def msgs(text="hi", images=()):
    if not images:
        return [Message("system", "sys"), Message("user", text)]
    return [Message("system", "sys"), Message("user", [TextPart(text)] + [ImagePart(b) for b in images])]


def ledger(client, event=None):
    recs = client.ledger.records()
    return [r for r in recs if event is None or r["event"] == event]


# ---------------------------------------------------------------- body and parsing
def test_success_body_and_ledger(make_client):
    srv = FakeServer([completion_body("hello")])
    c = make_client(srv)
    r = c.complete(msgs("q", [PNG_A]), GenConfig(reasoning_effort="low", max_completion_tokens=100),
                   purpose="unit", run_id="run1")
    assert (r.status, r.text, r.attempts, r.cached, r.images) == ("success", "hello", 1, False, 1)
    assert r.usage["prompt_tokens"] == 10 and r.usage["reasoning_tokens"] == 1
    assert r.finish_reason == "stop" and len(r.request_hash) == 64
    req = srv.requests[0]
    assert req.url == "https://llm.invalid/v1/chat/completions"
    assert req.headers["authorization"] == f"Bearer {FAKE_KEY}"
    body = srv.bodies()[0]
    assert body["model"] == "m-test" and body["reasoning_effort"] == "low"
    assert body["max_completion_tokens"] == 100 and "max_tokens" not in body
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    img = body["messages"][1]["content"][1]
    assert img["type"] == "image_url" and img["image_url"]["detail"] == "high"
    assert img["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(PNG_A).decode()
    d, res = ledger(c, "dispatch"), ledger(c, "result")
    assert len(d) == 1 and len(res) == 1
    for k in ("t", "ts", "day", "run_id", "purpose", "request_hash", "images", "session_id"):
        assert k in d[0]
    assert d[0]["run_id"] == "run1" and d[0]["purpose"] == "unit" and d[0]["images_new"] == 1
    assert res[0]["status"] == "success" and res[0]["usage"]["total_tokens"] == 12 and "latency_s" in res[0]
    text = c.ledger.path.read_text()
    assert "hello" not in text and '"q"' not in text and "sys" not in text.replace("session_id", "")


@pytest.mark.parametrize("body, status", [
    (completion_body("partial", finish="length"), "truncated"),
    (completion_body(None, finish="content_filter"), "refusal"),
    (completion_body("", refusal="I can't"), "refusal"),
    (completion_body("not json at all"), "success"),   # malformed answers are the caller's business
])
def test_statuses(make_client, body, status):
    c = make_client(FakeServer([body]))
    r = c.complete(msgs(), run_id="r")
    assert r.status == status and r.attempts == 1


def test_image_detail_override_and_jpeg(make_client, run_dir):
    p = run_dir / "x.jpg"
    p.write_bytes(PNG_A)
    srv = FakeServer()
    c = make_client(srv)
    c.complete([Message("user", [ImagePart.from_path(p, detail="low")])], run_id="r")
    url = srv.bodies()[0]["messages"][0]["content"][0]["image_url"]
    assert url["detail"] == "low" and url["url"].startswith("data:image/jpeg;base64,")


# ---------------------------------------------------------------- retries
def test_retries_are_charged(make_client):
    srv = FakeServer([500, (429, {"retry-after": "7"}), httpx.ConnectError("boom"), completion_body("late ok")])
    c = make_client(srv, max_attempts=4)
    r = c.complete(msgs(), run_id="r")
    assert r.status == "success" and r.text == "late ok" and r.attempts == 4 and srv.calls == 4
    assert len(ledger(c, "dispatch")) == 4
    assert [x["status"] for x in ledger(c, "result")] == ["api_failure"] * 3 + ["success"]
    st = c.budget_status("r")  # retries charged to the ledger, not to the run's requests
    assert st.requests_used == 1 and st.attempts_used == 4 and st.session_left == c.budget.max_requests_per_session - 4
    assert len(c.slept) == 3 and c.slept[1] >= 7.0     # retry-after respected (never earlier)
    assert 0.75 * 2 <= c.slept[0] <= 1.25 * 2          # exponential base with jitter


def test_default_max_three_attempts(make_client):
    srv = FakeServer(default=503)
    c = make_client(srv)
    r = c.complete(msgs(), run_id="r")
    assert r.status == "api_failure" and r.attempts == 3 and srv.calls == 3
    assert "503" in r.error


def test_timeout_is_retried_and_charged(make_client):
    srv = FakeServer([httpx.ReadTimeout("slow"), completion_body("x")])
    c = make_client(srv)
    r = c.complete(msgs(), run_id="r")
    assert r.status == "success" and r.attempts == 2 and c.budget_status("r").requests_used == 1
    assert c.budget_status("r").attempts_used == 2


@pytest.mark.parametrize("status", [400, 401, 404, 422])
def test_client_errors_not_retried(make_client, status):
    srv = FakeServer(default=status)
    c = make_client(srv)
    r = c.complete(msgs(), run_id="r")
    assert r.status == "api_failure" and r.attempts == 1 and srv.calls == 1


def test_non_json_200_not_retried(make_client):
    srv = FakeServer([lambda req: httpx.Response(200, text="<html>")])
    r = make_client(srv).complete(msgs(), run_id="r")
    assert r.status == "api_failure" and srv.calls == 1


# ---------------------------------------------------------------- budgets
def test_budget_refusal_sends_nothing(make_client):
    srv = FakeServer()
    c = make_client(srv, budget=Budget(max_requests_per_run=2))
    assert c.complete(msgs("a"), run_id="r").status == "success"
    assert c.complete(msgs("b"), run_id="r").status == "success"
    r = c.complete(msgs("c"), run_id="r")
    assert r.status == "budget_exhausted" and r.attempts == 0 and srv.calls == 2
    assert len(ledger(c, "refused")) == 1 and len(ledger(c, "dispatch")) == 2
    assert c.complete(msgs("d"), run_id="other").status == "success"   # per-run limit only


def test_retries_do_not_consume_the_run_budget(make_client):
    """The retries of a request are not charged to the run's max_requests (a 5xx on the last allowed request is retried)
    but they are charged to the session cap, which stops them."""
    srv = FakeServer([500, 500, completion_body("ok")])
    c = make_client(srv, budget=Budget(max_requests_per_run=1), max_attempts=5)
    r = c.complete(msgs(), run_id="r")
    assert r.status == "success" and r.attempts == 3 and srv.calls == 3
    assert c.complete(msgs("b"), run_id="r").status == "budget_exhausted"   # the run's one request is used


def test_retries_stop_at_session_budget(make_client):
    srv = FakeServer(default=500)
    c = make_client(srv, budget=Budget(max_requests_per_run=2, max_requests_per_session=2), max_attempts=5)
    r = c.complete(msgs(), run_id="r")
    assert r.status == "budget_exhausted" and r.attempts == 2 and srv.calls == 2
    assert "500" in r.error and r.error.startswith("session request budget exhausted")


def test_error_body_200_is_retryable_api_failure(make_client):
    """HTTP 200 with an ``error`` member or without ``choices`` is a transport failure."""
    srv = FakeServer([lambda req: httpx.Response(200, json={"error": {"message": "upstream overloaded"}}),
                      lambda req: httpx.Response(200, json={"id": "x", "choices": []}),
                      lambda req: httpx.Response(200, json={"id": "y"})])
    c = make_client(srv)
    r = c.complete(msgs(), run_id="r")
    assert r.status == "api_failure" and r.attempts == 3 and srv.calls == 3 and r.text is None
    assert "no choices" in r.error
    res = ledger(c, "result")
    assert [x["kind"] for x in res] == ["retryable"] * 3 and res[0]["error_kind"] == "error_body"
    srv2 = FakeServer([lambda req: httpx.Response(200, json={"error": "boom"}), completion_body("fine")])
    r2 = make_client(srv2).complete(msgs(), run_id="r2")
    assert r2.status == "success" and r2.text == "fine" and r2.attempts == 2


def test_400_with_a_route_marker_is_retried(make_client):
    """A route may name HTTP 400 bodies that are transient (``transient_400_markers``); those are retried, bounded."""
    body = {"error": {"code": "model_not_found", "message": "The model m-test does not exist"}}
    markers = ("model_not_found",)
    srv = FakeServer([lambda req: httpx.Response(400, json=body), completion_body("ok")])
    c = make_client(srv, transient_400_markers=markers)
    r = c.complete(msgs(), run_id="r")
    assert r.status == "success" and r.attempts == 2 and c.budget_status("r").requests_used == 1
    srv = FakeServer([lambda req: httpx.Response(400, json=body)] * 3)
    r = make_client(srv, transient_400_markers=markers).complete(msgs(), run_id="r3")
    assert r.status == "api_failure" and r.attempts == 3 and "model_not_found" in r.error   # bounded


def test_400_is_fatal_without_route_markers(make_client):
    """Default: no transient markers, so the same HTTP 400 fails at once (one attempt)."""
    body = {"error": {"code": "model_not_found", "message": "The model m-test does not exist"}}
    srv = FakeServer([lambda req: httpx.Response(400, json=body), completion_body("ok")])
    r = make_client(srv).complete(msgs(), run_id="r")
    assert r.status == "api_failure" and r.attempts == 1 and srv.calls == 1


def test_other_400_still_fatal(make_client):
    srv = FakeServer([lambda req: httpx.Response(400, json={"error": {"code": "invalid_request"}})])
    r = make_client(srv).complete(msgs(), run_id="r")
    assert r.status == "api_failure" and r.attempts == 1


def test_image_budget_counts_distinct_images(make_client):
    srv = FakeServer()
    c = make_client(srv, budget=Budget(max_images_per_run=2))
    assert c.complete(msgs("1", [PNG_A, PNG_B]), run_id="r").status == "success"
    assert c.complete(msgs("2", [PNG_A, PNG_B]), run_id="r").status == "success"   # retained images: free
    r = c.complete(msgs("3", [PNG_B, PNG_C]), run_id="r")
    assert r.status == "budget_exhausted" and srv.calls == 2
    st = c.budget_status("r")
    assert st.images_used == 2 and st.images_left == 0


def test_session_and_day_limits(make_client, run_dir):
    t = [1_800_000_000.0]
    srv = FakeServer()
    budget = Budget(max_requests_per_session=3, max_requests_per_day=4, max_wall_s_per_run=None)
    a = make_client(srv, budget=budget, session_id="A", clock=lambda: t[0])
    for i in range(3):
        assert a.complete(msgs(str(i)), run_id=f"a{i}").status == "success"
    assert a.complete(msgs("x"), run_id="a9").status == "budget_exhausted"           # session A spent
    b = make_client(srv, budget=budget, session_id="B", clock=lambda: t[0])
    assert b.complete(msgs("y"), run_id="b1").status == "success"
    r = b.complete(msgs("z"), run_id="b2")
    assert r.status == "budget_exhausted" and "daily" in r.error                     # day total = 4
    t[0] += 86400                                                                     # next calendar day
    assert b.complete(msgs("w"), run_id="b3").status == "success"
    assert srv.calls == 5


def test_wall_time_limit(make_client):
    t = [1_800_000_000.0]
    c = make_client(FakeServer(), budget=Budget(max_wall_s_per_run=60), clock=lambda: t[0])
    assert c.complete(msgs("1"), run_id="r").status == "success"
    t[0] += 61
    r = c.complete(msgs("2"), run_id="r")
    assert r.status == "budget_exhausted" and "wall" in r.error


def test_per_run_budget_override_and_wire(make_client):
    c = make_client(FakeServer())
    c.set_run_budget("r", Budget(max_requests_per_run=4, max_images_per_run=3))
    w = c.budget_status("r").to_wire()
    assert (w.requests_left, w.images_left, w.must_finalize, w.warn) == (4, 3, False, None)
    c.complete(msgs("1"), run_id="r")
    assert c.budget_status("r").to_wire().warn == "LOW_BUDGET"
    c.complete(msgs("2"), run_id="r")
    c.complete(msgs("3"), run_id="r")
    w = c.budget_status("r").to_wire()
    assert w.requests_left == 1 and w.must_finalize


def test_ledger_persists_across_instances(make_client):
    srv = FakeServer()
    make_client(srv, budget=Budget(max_requests_per_run=2)).complete(msgs(), run_id="r")
    c2 = make_client(srv, budget=Budget(max_requests_per_run=2))
    assert c2.budget_status("r").requests_used == 1
    c2.complete(msgs("b"), run_id="r")
    assert c2.complete(msgs("c"), run_id="r").status == "budget_exhausted"


# ---------------------------------------------------------------- cache
def test_cache_hits_are_free_and_marked(make_client, run_dir):
    srv = FakeServer([completion_body("cached answer"), 400])
    cache = RequestCache(run_dir / "cache")
    c = make_client(srv, cache=cache, budget=Budget(max_requests_per_run=1))
    r1 = c.complete(msgs("same"), run_id="r")
    r2 = c.complete(msgs("same"), run_id="r")
    assert (r1.cached, r2.cached, r2.text, r2.attempts, r2.status) == (False, True, "cached answer", 0, "success")
    assert srv.calls == 1 and c.budget_status("r").requests_used == 1
    hit = ledger(c, "cache_hit")
    assert len(hit) == 1 and hit[0]["cached"] is True
    c2 = make_client(srv, cache=cache)
    assert c2.complete(msgs("other"), run_id="q").status == "api_failure"
    assert len(cache) == 1                                                            # failures not cached


# ---------------------------------------------------------------- cancellation
def test_cancel_mid_request_discards_late_response(make_client, run_dir):
    release = threading.Event()
    started = threading.Event()

    def slow(req):
        started.set()
        release.wait(10)
        return httpx.Response(200, json=completion_body("LATE TEXT"))

    srv = FakeServer([slow])
    cache = RequestCache(run_dir / "cache")
    c = make_client(srv, cache=cache)
    tok = CancelToken()
    threading.Thread(target=lambda: (started.wait(5), tok.cancel())).start()
    t0 = time.monotonic()
    r = c.complete(msgs(), run_id="r", cancel_token=tok)
    assert time.monotonic() - t0 < 5
    release.set()
    time.sleep(0.1)
    assert r.status == "cancelled" and r.text is None and r.attempts == 1
    assert len(cache) == 0
    res = ledger(c, "result")
    assert [x["status"] for x in res] == ["cancelled"]
    assert c.budget_status("r").requests_used == 1                                   # charged
    assert "LATE TEXT" not in c.ledger.path.read_text()


def test_cancel_before_dispatch_sends_nothing(make_client):
    srv = FakeServer()
    c = make_client(srv)
    tok = CancelToken()
    tok.cancel()
    r = c.complete(msgs(), run_id="r", cancel_token=tok)
    assert r.status == "cancelled" and srv.calls == 0 and c.budget_status("r").requests_used == 0


def test_cancel_during_backoff(make_client):
    tok = CancelToken()

    def sleep(s, t):
        tok.cancel()
        return True

    srv = FakeServer(default=500)
    r = make_client(srv, sleep=sleep).complete(msgs(), run_id="r", cancel_token=tok)
    assert r.status == "cancelled" and srv.calls == 1


def test_threading_event_as_cancel_token(make_client):
    ev = threading.Event()
    ev.set()
    assert make_client(FakeServer()).complete(msgs(), run_id="r", cancel_token=ev).status == "cancelled"


# ---------------------------------------------------------------- key hygiene
def test_key_never_leaks(make_client, run_dir, caplog):
    def echo(req):  # a hostile server echoing the credential back in the error body
        return httpx.Response(401, text=f"invalid key: {req.headers['authorization']}")

    caplog.set_level(logging.DEBUG)
    cache = RequestCache(run_dir / "cache")
    srv = FakeServer([echo, httpx.ConnectError(f"conn failed {FAKE_KEY}"), completion_body("fine")])
    c = make_client(srv, cache=cache)
    r1 = c.complete(msgs("a"), run_id="r")
    r2 = c.complete(msgs("b"), run_id="r")
    assert r1.status == "api_failure" and "[REDACTED]" in r1.error and FAKE_KEY not in r1.error
    assert r2.status == "success"
    blobs = [caplog.text, c.ledger.path.read_text(), repr(c), repr(r1), repr(r2), repr(c.__dict__)]
    blobs += [p.read_text() for p in (run_dir / "cache").rglob("*.json")]
    blobs += [p.read_text() for p in run_dir.rglob("*") if p.is_file() and p.name != "fake_key.txt"
              and p.suffix != ".lock"]
    for b in blobs:
        assert FAKE_KEY not in b
    assert FAKE_KEY not in r1.request_hash


def test_missing_key_file_is_uncharged_failure(make_client, run_dir):
    srv = FakeServer()
    c = make_client(srv, api_key_file=run_dir / "nope.txt")
    r = c.complete(msgs(), run_id="r")
    assert r.status == "api_failure" and "nope.txt" in r.error and srv.calls == 0
    assert c.budget_status("r").requests_used == 0


def test_no_network_guard_without_transport(make_client):
    c = make_client(FakeServer(), transport=None)
    r = c.complete(msgs(), run_id="r")
    assert r.status == "api_failure" and "network disabled" in r.error and r.attempts == 0


# ---------------------------------------------------------------- concurrency
def test_global_concurrency_one(make_client):
    def slow(req):
        time.sleep(0.15)
        return httpx.Response(200, json=completion_body())

    srv = FakeServer(default=slow)
    clients = [make_client(srv, budget=Budget(max_concurrency=1)) for _ in range(3)]
    ths = [threading.Thread(target=lambda c=c, i=i: c.complete(msgs(str(i)), run_id=f"run{i}"))
           for i, c in enumerate(clients)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert srv.calls == 3 and srv.max_in_flight == 1


def test_one_in_flight_per_run(make_client):
    def slow(req):
        time.sleep(0.1)
        return httpx.Response(200, json=completion_body())

    srv = FakeServer(default=slow)
    c = make_client(srv, budget=Budget(max_concurrency=4), route_max_concurrency=4)
    ths = [threading.Thread(target=lambda i=i: c.complete(msgs(str(i)), run_id="same")) for i in range(3)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert srv.calls == 3 and srv.max_in_flight == 1


# ---------------------------------------------------------------- config
def test_from_config_reads_route(run_dir):
    c = LLMClient.from_config("openai:some-model", ledger_path=run_dir / "l.jsonl")
    assert c.model == "some-model" and c.base_url == "https://api.openai.com/v1" and c.route == "openai"
    assert c.max_tokens_param == "max_completion_tokens" and c.image_detail == "high"
    assert c.budget.max_requests_per_session == 200 and c.budget.max_requests_per_day == 1000
    assert c.budget.max_concurrency == 4 and c.route_max_concurrency is None and c.cache is None
    assert resolve_repo_path(DEFAULT_LEDGER).is_relative_to(REPO_ROOT)


def test_genconfig_validation():
    with pytest.raises(ValueError):
        GenConfig(reasoning_effort="extreme")
    with pytest.raises(ValueError):
        GenConfig(max_completion_tokens=0)
