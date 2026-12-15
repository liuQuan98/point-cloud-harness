"""Patient mode: WaitPolicy on LLMClient over httpx.MockTransport with a fake clock. No network, no real key, no real
sleeping."""

import json

import httpx
import pytest

from llm_fakes import FakeServer, completion_body
from pcharness.llm import Budget, CancelToken, Message, WaitPolicy
from pcharness.llm.base import ACCOUNT_PROBE_S, WAIT_LOG_PREFIX, WAIT_SCHEDULE_S
from pcharness.llm.client import is_account_state

T0 = 1_800_000_000.0


def msgs(text="hi"):
    return [Message("system", "sys"), Message("user", text)]


def body(status, payload, headers=None):
    return lambda req: httpx.Response(status, json=payload, headers=headers or {})


@pytest.fixture
def patient(make_client, run_dir):
    """``patient(server, max_wait_s=..., on_sleep=None, **client_kw) -> (client, policy, clock, lines)``: a client
    with a WaitPolicy, a fake clock advanced by the fake sleep (sleeps recorded in ``client.slept``)."""

    def make(server, max_wait_s=36 * 3600.0, on_sleep=None, **kw):
        t = [T0]
        lines: list[str] = []
        policy = WaitPolicy(max_wait_s, waiting_file=run_dir / "exp" / "WAITING.json", log=lines.append)
        slept: list[float] = []

        def sleep(s, tok):
            slept.append(s)
            if on_sleep is not None and on_sleep(s, tok):
                return True
            t[0] += s
            return False
        c = make_client(server, sleep=sleep, clock=lambda: t[0], wait_policy=policy, **kw)
        c.slept = slept
        return c, policy, t, lines

    return make


def results(client):
    return [r for r in client.ledger.records() if r["event"] == "result"]


def test_502_five_times_then_success_charged_once(patient):
    srv = FakeServer([502] * 5 + [completion_body("ok")])
    c, pol, t, lines = patient(srv)
    r = c.complete(msgs(), run_id="r")
    assert (r.status, r.text, r.attempts, r.infra_attempts) == ("success", "ok", 6, 5)
    assert c.slept == list(WAIT_SCHEDULE_S[:5]) == [30, 60, 120, 300, 600]
    assert r.wait_s == pytest.approx(1110) and pol.total_wait_s == pytest.approx(1110)
    st = c.budget_status("r")
    assert (st.requests_used, st.attempts_used) == (1, 1)           # the completion is the only charge
    with c.ledger.transaction() as led:
        assert led.counts.session["s1"] == 1 and led.counts.infra_session["s1"] == 5
        assert led.counts.runs["r"].infra_attempts == 5
    infra = [x for x in results(c) if x.get("infra_attempt")]
    assert len(infra) == 5 and all(x["charge_day"] and x["budget_scope"] == "chat" for x in infra)
    assert [ln.split()[1] for ln in lines] == ["state=waiting"] * 5 + ["state=resumed"]
    assert all(ln.startswith(WAIT_LOG_PREFIX + " ") for ln in lines) and "kind=outage" in lines[0]
    assert not pol.waiting and pol.stop is None and pol.infra_attempts == 5
    payload = r.to_event_payload()
    assert payload["infra_attempts"] == 5 and payload["wait_s"] == pytest.approx(1110)


def test_out_of_credit_probes_every_30_min_and_waiting_file(patient, run_dir):
    wf = run_dir / "exp" / "WAITING.json"
    seen = []

    def on_sleep(s, tok):
        seen.append(json.loads(wf.read_text()))
        return False
    quota = {"error": {"message": "You exceeded your current quota", "code": "insufficient_quota"}}
    srv = FakeServer([body(402, {"error": {"message": "payment required"}}), body(429, quota),
                      body(200, {"error": {"message": "Your credit balance is too low"}}), completion_body("ok")])
    c, pol, t, lines = patient(srv, on_sleep=on_sleep)
    pol.item = "scanqa/val-1"
    r = c.complete(msgs(), run_id="r")
    assert r.status == "success" and r.infra_attempts == 3
    assert c.slept == [ACCOUNT_PROBE_S] * 3 == [1800.0] * 3
    assert [s["kind"] for s in seen] == ["out_of_credit"] * 3
    first = seen[0]
    assert {"reason", "kind", "since", "attempts", "next_probe", "item"} <= set(first)
    assert first["item"] == "scanqa/val-1" and first["attempts"] == 1 and "402" in first["reason"]
    assert [s["attempts"] for s in seen] == [1, 2, 3] and seen[0]["since"] == seen[2]["since"]
    assert seen[1]["next_probe"] != seen[0]["next_probe"]
    assert not wf.exists()                                            # removed when the request succeeded
    assert "kind=out_of_credit" in lines[0] and "item=scanqa/val-1" in lines[0] and "next_probe=20" in lines[0]
    assert lines[-1].startswith("PCH_WAIT state=resumed")


def test_account_state_classification():
    assert is_account_state(401, "") and is_account_state(402, "") and is_account_state(403, "")
    assert is_account_state(429, '{"error":{"code":"insufficient_quota"}}')
    assert is_account_state(400, "Your credit balance is too low to access the API")
    assert is_account_state(500, "billing hard limit reached") and is_account_state(503, "insufficient funds")
    assert is_account_state(500, '{"code":"credit_balance_low"}')
    assert not is_account_state(502, "upstream load balancer error") and not is_account_state(500, "boom")
    assert not is_account_state(400, '{"error":{"code":"model_not_found"}}')


def test_wait_ceiling_stops_with_a_last_probe_at_the_ceiling(patient, run_dir):
    c, pol, t, lines = patient(FakeServer(default=503), max_wait_s=3600)
    r = c.complete(msgs(), run_id="r")
    assert r.status == "api_failure" and pol.stop == "wait_ceiling" and "wait ceiling" in r.error
    assert c.slept == [30, 60, 120, 300, 600, 1800, 690]              # shortened to land on the ceiling
    assert pol.total_wait_s == pytest.approx(3600) and r.infra_attempts == 8
    assert lines[-1].startswith("PCH_WAIT state=stopped") and not (run_dir / "exp" / "WAITING.json").exists()


def test_persistent_other_4xx_stops_after_three_attempts(patient):
    srv = FakeServer(default=422)
    c, pol, t, lines = patient(srv)
    r = c.complete(msgs(), run_id="r")
    assert r.status == "api_failure" and pol.stop == "rejected" and srv.calls == 3
    assert c.slept == [30, 60] and "rejected the request 3 times" in r.error
    assert "kind=rejected" in lines[0]


def test_bad_json_200_and_408_are_outages(patient):
    srv = FakeServer([lambda req: httpx.Response(200, text=""), 408, completion_body()])
    c, pol, t, lines = patient(srv)
    r = c.complete(msgs(), run_id="r")
    assert r.status == "success" and c.slept == [30, 60] and pol.stop is None
    assert all("kind=outage" in ln for ln in lines)


def test_retry_after_honoured_up_to_30_min(patient):
    srv = FakeServer([(503, {"retry-after": "45"}), (429, {"retry-after": "7200"}), completion_body()])
    c, pol, t, lines = patient(srv)
    assert c.complete(msgs(), run_id="r").status == "success"
    assert c.slept == [45, 1800]


def test_cancel_during_wait_removes_the_file(patient, run_dir):
    tok = CancelToken()

    def on_sleep(s, t):
        assert (run_dir / "exp" / "WAITING.json").exists()
        tok.cancel()
        return True
    c, pol, t, lines = patient(FakeServer(default=503), on_sleep=on_sleep)
    r = c.complete(msgs(), run_id="r", cancel_token=tok)
    assert r.status == "cancelled" and lines[-1].startswith("PCH_WAIT state=cancelled")
    assert not (run_dir / "exp" / "WAITING.json").exists() and not pol.waiting


def test_keyboard_interrupt_during_wait_removes_the_file(patient, run_dir):
    def on_sleep(s, t):
        raise KeyboardInterrupt
    c, pol, t, lines = patient(FakeServer(default=503), on_sleep=on_sleep)
    with pytest.raises(KeyboardInterrupt):
        c.complete(msgs(), run_id="r")
    assert not (run_dir / "exp" / "WAITING.json").exists() and lines[-1].startswith("PCH_WAIT state=cancelled")


def test_experiment_cap_not_charged_for_failed_attempts(patient, make_client):
    cap = Budget(max_requests_per_session=2, max_requests_per_day=10**9, scope="experiment")
    c, pol, t, lines = patient(FakeServer([502] * 5 + [completion_body("a"), completion_body("b")]), budget=cap)
    assert c.complete(msgs("1"), run_id="r1").status == "success"
    assert c.complete(msgs("2"), run_id="r2").status == "success"     # 7 attempts sent, 2 charged
    assert c.budget_status("r3").session_left == 0
    with c.ledger.transaction() as led:
        assert led.counts.session["s1"] == 2 and sum(led.counts.day_experiment.values()) == 2
    # bounded retries (no policy): the same outage spends the cap
    plain = make_client(FakeServer([502, 502, completion_body()]), budget=cap, session_id="s2")
    assert plain.complete(msgs("x"), run_id="q").status == "budget_exhausted"


def test_wall_budget_excludes_waits(patient):
    c, pol, t, lines = patient(FakeServer([502, 502, 502, completion_body(), completion_body()]),
                               budget=Budget(max_wall_s_per_run=60))
    assert c.complete(msgs("1"), run_id="r").status == "success"     # 210 s of waiting > 60 s wall budget
    assert c.paused_s("r") == pytest.approx(210)
    t[0] += 10
    assert c.complete(msgs("2"), run_id="r").status == "success"
    t[0] += 61
    assert c.complete(msgs("3"), run_id="r").status == "budget_exhausted"


def test_timeout_attempt_duration_is_off_the_wall_budget(patient):
    t_box = {}

    def slow(req):
        t_box["t"][0] += 100                                           # the attempt itself takes 100 s
        raise httpx.ReadTimeout("slow")
    c, pol, t, lines = patient(FakeServer([slow, completion_body()]), budget=Budget(max_wall_s_per_run=60))
    t_box["t"] = t
    assert c.complete(msgs(), run_id="r").status == "success"
    assert c.paused_s("r") == pytest.approx(130)


def test_unclassified_failure_is_not_waited_out(patient):
    c, pol, t, lines = patient(FakeServer([RuntimeError("transport bug")]))
    r = c.complete(msgs(), run_id="r")
    assert r.status == "api_failure" and c.slept == [] and lines == [] and r.infra_attempts == 1


def test_no_policy_keeps_bounded_retries(make_client):
    c = make_client(FakeServer(default=402))
    r = c.complete(msgs(), run_id="r")
    assert r.status == "api_failure" and r.attempts == 1 and r.infra_attempts == 0      # unchanged
    c = make_client(FakeServer(default=503))
    r = c.complete(msgs(), run_id="r2")
    assert r.attempts == 3 and c.budget_status("r2").attempts_used == 3                # every attempt charged
