"""Fixtures for the LLM client tests. No test here uses the network or the real API key (except ``live``-marked tests,
which are skipped unless ``PCH_LIVE_API=1``)."""

import httpx
import pytest

from llm_fakes import FAKE_KEY


def pytest_configure(config):
    config.addinivalue_line("markers", "live: makes real API calls; skipped unless PCH_LIVE_API=1")


@pytest.fixture(autouse=True)
def _offline(request, monkeypatch, run_dir):
    """Point the key file at a fake key under the test dir and forbid real network for un-injected clients."""
    if request.node.get_closest_marker("live"):
        yield
        return
    key = run_dir / "fake_key.txt"
    key.write_text(FAKE_KEY + "\n")
    monkeypatch.setenv("PCH_API_KEY_FILE", str(key))
    monkeypatch.setenv("PCH_LLM_NO_NETWORK", "1")
    monkeypatch.setenv("PCH_SESSION_ID", "test-session")
    yield


@pytest.fixture
def fake_key_file(run_dir):
    """Path of the fake key file written by the autouse fixture."""
    return run_dir / "fake_key.txt"


@pytest.fixture
def make_client(run_dir, fake_key_file):
    """Factory: ``make_client(server, **kw) -> LLMClient`` with a MockTransport, the fake key, a ledger under the test
    dir and a no-op backoff sleep that records delays in ``client.slept``."""
    from pcharness.llm import LLMClient

    def make(server, **kw):
        slept = []

        def sleep(s, tok):
            slept.append(s)
            return False

        params = dict(base_url="https://llm.invalid/v1", model="m-test", route="test", api_key_file=fake_key_file,
                      image_detail="high",
                      transport=httpx.MockTransport(server), ledger_path=run_dir / "ledger.jsonl", sleep=sleep,
                      session_id="s1")
        params.update(kw)
        c = LLMClient(**params)
        c.slept = slept
        return c

    return make
