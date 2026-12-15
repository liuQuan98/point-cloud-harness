"""Smoke harness offline (MockTransport), plus the live smoke tests (skipped unless PCH_LIVE_API=1; 3 calls)."""

import os
import threading

import httpx
import pytest

from llm_fakes import FakeServer, completion_body
from pcharness.llm import Budget, LLMClient
from pcharness.llm.smoke import CHECKS, expected_status, main, run_check

LIVE = os.environ.get("PCH_LIVE_API") == "1"


def test_smoke_requires_yes(capsys):
    assert main(["--llm", "openai:m"]) == 2
    assert "Re-run with --yes" in capsys.readouterr().out
    with pytest.raises(SystemExit):   # no default route
        main(["--yes"])


def test_smoke_checks_offline(make_client):
    release = threading.Event()

    def slow(req):
        release.wait(10)
        return httpx.Response(200, json=completion_body("too late"))

    srv = FakeServer([completion_body("OK"), completion_body("red"), slow])
    c = make_client(srv, budget=Budget(max_requests_per_run=3, max_images_per_run=1), max_attempts=1)
    got = {ch: run_check(c, ch, "smoke-test", cancel_after_s=0.2) for ch in CHECKS}
    release.set()
    for ch, r in got.items():
        assert r.status in expected_status(ch), (ch, r)
    assert srv.calls == 3 and c.budget_status("smoke-test").requests_used == 3
    body = srv.bodies()[1]
    assert body["messages"][0]["content"][1]["type"] == "image_url"


# ---------------------------------------------------------------- live (opt-in)
@pytest.fixture
def live_client():
    """The route in ``$PCH_LIVE_LLM`` (``ROUTE[:MODEL]``), default repo ledger, no retries, one request per test."""
    return LLMClient.from_config(os.environ["PCH_LIVE_LLM"],
                                 budget=Budget(max_requests_per_run=1, max_images_per_run=1), max_attempts=1)


@pytest.mark.live
@pytest.mark.skipif(not (LIVE and os.environ.get("PCH_LIVE_LLM")),
                    reason="live API test: set PCH_LIVE_API=1 and PCH_LIVE_LLM=ROUTE[:MODEL] (1 call)")
@pytest.mark.parametrize("check", CHECKS)
def test_live_smoke(live_client, check):
    import time

    r = run_check(live_client, check, f"pytest-live-{check}-{time.strftime('%Y%m%d-%H%M%S')}")
    print(check, r.status, r.attempts, r.usage, r.latency_s)
    assert r.attempts == 1
    assert r.status in expected_status(check), r.error
