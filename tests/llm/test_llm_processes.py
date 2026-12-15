"""The day limit holds across two concurrent processes sharing one ledger (file-locked dispatch-time reservation)."""

import json
import subprocess
import sys
import textwrap
from collections import Counter

from pcharness.llm.client import REPO_ROOT

WORKER = textwrap.dedent("""
    import json, sys, httpx
    from pcharness.llm import Budget, LLMClient, Message
    ledger, key, session, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    def handler(req):
        return httpx.Response(200, json={"model": "m", "choices": [{"message": {"content": "ok"},
                                         "finish_reason": "stop"}], "usage": {"total_tokens": 1}})
    c = LLMClient(base_url="https://llm.invalid/v1", model="m", route="test", api_key_file=key,
                  transport=httpx.MockTransport(handler), ledger_path=ledger, session_id=session,
                  budget=Budget(max_requests_per_day=5, max_requests_per_session=100, max_requests_per_run=100))
    out = [c.complete([Message("user", f"{session}-{i}")], run_id=f"{session}-{i}").status for i in range(n)]
    print(json.dumps(out))
""")


def test_day_limit_across_two_processes(run_dir, fake_key_file):
    script = run_dir / "worker.py"
    script.write_text(WORKER)
    ledger = run_dir / "ledger.jsonl"
    env_cmd = [sys.executable, str(script), str(ledger), str(fake_key_file)]
    procs = [subprocess.Popen(env_cmd + [s, "5"], cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, env={"PYTHONPATH": str(REPO_ROOT), "PATH": "/usr/bin:/bin",
                                              "PCH_LLM_NO_NETWORK": "1"})
             for s in ("P1", "P2")]
    statuses = []
    for p in procs:
        out, err = p.communicate(timeout=120)
        assert p.returncode == 0, err
        statuses += json.loads(out.strip().splitlines()[-1])
    assert Counter(statuses) == {"success": 5, "budget_exhausted": 5}
    recs = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert sum(r["event"] == "dispatch" for r in recs) == 5
    assert sum(r["event"] == "refused" for r in recs) == 5
