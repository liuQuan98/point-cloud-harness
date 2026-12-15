"""The benchmark runner's episode loop and experiment directory: Ctrl-C, resume rules, the outage breaker, transport
retries outside the item's request cap, the hard call cap below the worst case, resume locks and provenance, the
results-file repair, the tool watchdog, patient mode (outages and empty credit waited out in place, the wait ceiling,
persistent 4xx, Ctrl-C while waiting, ``--no-patient``), the process-safe directory lock (also without ``fcntl``),
and the parallel worker orchestration. Offline only: mock clients on synthetic fixture scenes; constructing
``LLMClient`` is a failure."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import signal
import sys
import threading
from pathlib import Path

import pytest
from loop_fixtures import GENERIC, cfg, items, run_batch, run_json

from pcharness.eval.bench import expio
from pcharness.eval.bench.episode_loop import add_robustness_args, locked_mismatch
from pcharness.eval.bench.expio import (append_result, harness_info, latest_rows, needs_rerun, read_experiment,
                                        read_results, repair_results, update_experiment, write_experiment)

T0 = 1_800_000_000.0


@pytest.fixture(autouse=True)
def _no_live_llm(monkeypatch):
    import pcharness.llm.client as client

    def boom(*a, **k):
        raise AssertionError("LLMClient must not be constructed in episode loop tests")
    monkeypatch.setattr(client.LLMClient, "__init__", boom)


def _patch_tool(monkeypatch, tool: str, fn) -> None:
    from pcharness.tools.registry import ToolRegistry

    orig = ToolRegistry.call

    def call(self, name, args, ctx):
        if name == tool:
            fn()
        return orig(self, name, args, ctx)
    monkeypatch.setattr(ToolRegistry, "call", call)


class FakeTime:
    """Fake clock + sleep for a MockLLM; ``on_sleep(seconds)`` runs before the clock advances."""

    def __init__(self, on_sleep=None):
        self.t = T0
        self.slept: list[float] = []
        self.on_sleep = on_sleep

    def clock(self) -> float:
        return self.t

    def sleep(self, s: float, tok) -> bool:
        self.slept.append(s)
        if self.on_sleep is not None:
            self.on_sleep(s)
        self.t += s
        return False


def _mock(fn, ft: FakeTime, max_requests=4, experiment_calls=None):
    from pcharness.agent.backends import run_budget
    from pcharness.llm import MockLLM

    return MockLLM(fn, budget=run_budget(max_requests, None, None, experiment_calls), max_attempts=3,
                   sleep=ft.sleep, clock=ft.clock)


# ------------------------------------------------------------------------------------------------ Ctrl-C, resume
def test_keyboard_interrupt_in_tool_writes_no_row_and_resume_reruns(run_dir, monkeypatch):
    todo = items(2)
    c = cfg(run_dir)
    exp = run_dir / "eval" / "e1"
    hits = [0]

    def interrupt():
        hits[0] += 1
        if hits[0] == 2:  # the second item's first propose: Ctrl-C inside a tool
            raise KeyboardInterrupt
    _patch_tool(monkeypatch, "candidate.propose", interrupt)
    logs: list[str] = []
    assert run_batch(c, todo, log=logs.append) == 130
    rows = read_results(exp)
    assert [r["run_key"] for r in rows] == [todo[0].key]           # the interrupted item has no row
    assert any("interrupted" in m and "re-runs on resume" in m for m in logs)
    assert run_json(exp, todo[1].key)["outcome"]["outcome"] == "cancelled"   # flushed and closed
    monkeypatch.undo()
    import pcharness.llm.client as client
    monkeypatch.setattr(client.LLMClient, "__init__", lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    logs.clear()
    assert run_batch(c, todo, log=logs.append) == 0
    assert any("1 already finished, 1 to run" in m for m in logs)
    assert latest_rows(exp)[todo[1].key]["status"] == "done"
    assert (exp / f"{todo[1].key}.incomplete-1").is_dir()


def test_old_cancelled_and_api_failure_rows_are_rerun():
    assert needs_rerun(None)
    assert needs_rerun({"status": "done", "outcome": "cancelled"})
    assert needs_rerun({"status": "done", "outcome": "incomplete"})
    assert needs_rerun({"status": "done", "outcome": "failed", "reason": "LLM api_failure: HTTP 503"})
    for st in ("api_failure", "cancelled", "incomplete", "tool_timeout", "budget_refused"):
        assert needs_rerun({"status": st, "outcome": "failed"})
    assert not needs_rerun({"status": "done", "outcome": "answer"})
    assert not needs_rerun({"status": "done", "outcome": "failed", "reason": "runner: X"})
    assert needs_rerun({"status": "done", "outcome": "failed", "reason": "runner: X"}, retry_failed=True)
    assert not needs_rerun({"status": "task_error", "outcome": "task_error"})
    assert needs_rerun({"status": "task_error", "outcome": "task_error"}, retry_failed=True)
    assert not needs_rerun({"status": "skipped", "outcome": "skipped"}, retry_failed=True)


# ------------------------------------------------------------------------------------------------ breaker, retries
def test_outage_breaker_stops_after_three_api_failures(run_dir):
    """``--no-patient``: three consecutive ``api_failure`` items stop the batch."""
    from pcharness.agent.backends import run_budget
    from pcharness.llm import MockLLM, MockReply

    down = MockLLM(lambda m: MockReply(kind="retryable", http_status=503), budget=run_budget(6, 12), max_attempts=3)
    logs: list[str] = []
    assert run_batch(cfg(run_dir, patient=False), items(5), log=logs.append, llm_factory=lambda *a: down) == 3
    rows = read_results(run_dir / "eval" / "e1")
    assert [r["status"] for r in rows] == ["api_failure"] * 3                # items 4 and 5 never started
    assert all(r["requests"] == 1 and r["attempts"] == 3 for r in rows)    # retries outside the item's cap
    assert any("3 consecutive items ended in api_failure" in m for m in logs)
    assert len(down.requests) == 9


def test_5xx_on_the_last_allowed_request_is_retried_not_no_answer(run_dir):
    from pcharness.agent.backends import ScriptPolicy, run_budget
    from pcharness.llm import MockLLM, MockReply

    pol, n = ScriptPolicy(GENERIC), [0]

    def fn(messages):
        n[0] += 1
        return MockReply(kind="retryable", http_status=502) if n[0] == 4 else pol(messages)
    llm = MockLLM(fn, budget=run_budget(4, 12), max_attempts=3)
    assert run_batch(cfg(run_dir, max_requests=4, patient=False), items(1), log=lambda m: None,
                     llm_factory=lambda *a: llm) == 0
    row = read_results(run_dir / "eval" / "e1")[0]
    assert (row["status"], row["outcome"]) == ("done", "answer")
    assert row["requests"] == 4 and row["attempts"] == 5 and row["turns"] == 4


# ------------------------------------------------------------------------------------------------ hard cap
def test_cap_below_worst_case_stops_cleanly_and_totals_accumulate(run_dir, monkeypatch):
    from pcharness.agent import backends
    from pcharness.agent.backends import ScriptPolicy, run_budget
    from pcharness.contracts import CONTRACTS_VERSION
    from pcharness.llm import MockLLM

    made: list[MockLLM] = []

    def fake_make_llm(spec, *, max_requests, max_images=12, experiment_calls=None, **kw):
        m = MockLLM(ScriptPolicy(GENERIC * 10), budget=run_budget(max_requests, max_images, None, experiment_calls),
                    max_attempts=2)
        made.append(m)
        return m
    monkeypatch.setattr(backends, "make_llm", fake_make_llm)
    c = cfg(run_dir, llm="openai:some-model", max_requests=4, patient=False)
    exp = run_dir / "eval" / "e1"
    logs: list[str] = []
    # worst case per item 4 x 2 = 8; cap 12: item 1 runs (4 calls), then 8 left >= 8: item 2 runs, then 4 < 8: stop
    assert run_batch(c, items(3), confirm_calls=12, log=logs.append) == 3
    assert [r["status"] for r in read_results(exp)] == ["done", "done"]
    msg = [m for m in logs if m.startswith("stopped before")][0]
    assert "4 calls left" in msg and "4 requests x 2 attempts = 8" in msg and "done 2/3" in msg
    assert "1 remaining" in msg and "calls charged this invocation 8" in msg
    assert read_experiment(exp)["calls_charged_total"] == 8
    assert run_batch(c, items(3), confirm_calls=12, log=logs.append) == 0       # resume in a new invocation
    ex = read_experiment(exp)
    assert ex["calls_charged_total"] == 12 and len(made) == 2
    assert ex["harness"]["contracts"] == CONTRACTS_VERSION and len(ex["prompt_sha256"]) == 1


# ------------------------------------------------------------------------------------------------ locks, provenance
def test_resume_locks_generation_settings_and_records_provenance(run_dir):
    todo = items(1)
    exp = run_dir / "eval" / "e1"
    assert run_batch(cfg(run_dir), todo, log=lambda m: None) == 0
    ex = read_experiment(exp)
    assert ex["harness"] == harness_info() and set(ex["harness"]) == {"git_head", "dirty", "contracts"}
    assert ex["data_profile"] and ex["reasoning_effort"] == "medium"
    run = run_json(exp, todo[0].key)
    assert run["config"]["harness"] == harness_info() and run["config"]["prompt_sha256"] == ex["prompt_sha256"][0]
    assert run["transcript_errors"] == 0
    for kw in ({"reasoning_effort": "high"}, {"max_completion_tokens": 8000}, {"keep_images": 2}):
        logs: list[str] = []
        assert run_batch(cfg(run_dir, **kw), todo, log=logs.append) == 1
        k = next(iter(kw))
        assert any(f"differs in ['{k}']" in m and "->" in m for m in logs)
    from loop_fixtures import LOCKED, LOCKED_DEFAULTS

    old = {k: v for k, v in ex.items() if k != "data_profile"}  # written before data_profile was recorded
    assert locked_mismatch(old, {**ex, "data_profile": "other"}, LOCKED, LOCKED_DEFAULTS) == []
    assert locked_mismatch(ex, {**ex, "data_profile": "other"}, LOCKED, LOCKED_DEFAULTS) == ["data_profile"]


def test_truncated_results_line_is_repaired_before_append(run_dir):
    exp = run_dir / "x"
    append_result(exp, {"run_key": "a", "status": "done"})
    with open(exp / "results.jsonl", "a", encoding="utf-8") as f:
        f.write('{"run_key": "b", "sta')                                   # crash mid-write
    assert [r["run_key"] for r in read_results(exp)] == ["a"]
    append_result(exp, {"run_key": "c", "status": "done"})
    assert [r["run_key"] for r in read_results(exp)] == ["a", "c"]
    side = list(exp.glob("results.jsonl.corrupt-*"))
    assert len(side) == 1 and side[0].read_text() == '{"run_key": "b", "sta'
    assert repair_results(exp) is None


def test_tool_watchdog_marks_tool_timeout_and_stops(run_dir, monkeypatch):
    release = threading.Event()
    _patch_tool(monkeypatch, "candidate.propose", lambda: release.wait(20))
    logs: list[str] = []
    try:
        assert run_batch(cfg(run_dir, tool_timeout_s=0.3), items(2), log=logs.append) == 3
    finally:
        release.set()
    rows = read_results(run_dir / "eval" / "e1")
    assert [(r["status"], r["outcome"]) for r in rows] == [("tool_timeout", "tool_timeout")]
    assert "candidate.propose" in rows[0]["reason"]
    assert any("cannot be killed" in m for m in logs)
    assert needs_rerun(rows[0])


# ------------------------------------------------------------------------------------------------ patient mode
def test_502_five_times_mid_episode_continues_same_item_cap_charged_once(run_dir, monkeypatch):
    from pcharness.agent import backends
    from pcharness.agent.backends import ScriptPolicy
    from pcharness.llm import MockReply

    exp = run_dir / "eval" / "e1"
    seen: list[dict] = []
    ft = FakeTime(lambda s: seen.append(json.loads((exp / "WAITING.json").read_text())))
    pol, n = ScriptPolicy(GENERIC), [0]

    def fn(messages):
        n[0] += 1
        return MockReply(kind="retryable", http_status=502) if 3 <= n[0] <= 7 else pol(messages)
    monkeypatch.setattr(backends, "make_llm", lambda spec, *, max_requests, experiment_calls=None, **kw:
                        _mock(fn, ft, max_requests, experiment_calls))
    todo = items(1)
    logs: list[str] = []
    # cap 4 = the item's 4 completions: the 5 failed attempts are not charged (bounded retries would be refused)
    assert run_batch(cfg(run_dir, llm="openai:some-model", max_requests=4), todo, confirm_calls=4,
                     log=logs.append) == 0
    rows = read_results(exp)
    assert len(rows) == 1
    r = rows[0]
    assert (r["status"], r["outcome"], r["requests"], r["turns"], r["attempts"]) == ("done", "answer", 4, 4, 4)
    assert r["infra_attempts"] == 5 and r["wait_s"] == pytest.approx(1110)
    assert ft.slept == [30, 60, 120, 300, 600]
    assert [s["attempts"] for s in seen] == [1, 2, 3, 4, 5] and {s["item"] for s in seen} == {todo[0].key}
    assert {s["kind"] for s in seen} == {"outage"} and not (exp / "WAITING.json").exists()
    waits = [m for m in logs if m.startswith("PCH_WAIT ")]
    assert len(waits) == 6 and waits[-1].startswith("PCH_WAIT state=resumed")
    run = run_json(exp, todo[0].key)
    assert run["config"]["patient"] is True and run["config"]["infra_attempts"] == 5
    assert run["config"]["wait_s"] == pytest.approx(1110)
    ex = read_experiment(exp)
    assert ex["calls_charged_total"] == 4 and ex["infra_attempts"] == 5 and ex["wait_s"] == pytest.approx(1110)
    assert ex["patient"] is True and ex["max_wait_h"] == 36.0


def test_out_of_credit_waits_with_30_min_probes(run_dir):
    from pcharness.agent.backends import ScriptPolicy
    from pcharness.llm import MockReply

    exp = run_dir / "eval" / "e1"
    seen: list[dict] = []
    ft = FakeTime(lambda s: seen.append(json.loads((exp / "WAITING.json").read_text())))
    pol, n = ScriptPolicy(GENERIC), [0]

    def fn(messages):
        n[0] += 1
        if n[0] in (2, 3, 4):
            return MockReply(kind="fatal", http_status=402, error_kind="out_of_credit",
                             error="HTTP 402: insufficient balance")
        return pol(messages)
    llm = _mock(fn, ft)
    logs: list[str] = []
    assert run_batch(cfg(run_dir, max_requests=4), items(1), log=logs.append, llm_factory=lambda *a: llm) == 0
    assert ft.slept == [1800.0] * 3
    assert [s["kind"] for s in seen] == ["out_of_credit"] * 3 and "insufficient balance" in seen[0]["reason"]
    assert all(set(s) >= {"reason", "kind", "since", "attempts", "next_probe", "item"} for s in seen)
    assert not (exp / "WAITING.json").exists()
    assert any(m.startswith("PCH_WAIT state=waiting kind=out_of_credit") for m in logs)
    assert read_results(exp)[0]["status"] == "done"


def test_wait_ceiling_exits_3_without_a_row_and_resumes(run_dir):
    from pcharness.agent.backends import ScriptPolicy
    from pcharness.llm import MockReply

    exp = run_dir / "eval" / "e1"
    todo = items(2)
    pol, n = ScriptPolicy(GENERIC), [0]

    def fn(messages):
        n[0] += 1
        return pol(messages) if n[0] == 1 else MockReply(kind="retryable", http_status=503)
    ft = FakeTime()
    c = cfg(run_dir, max_requests=4, max_wait_h=1.0)
    logs: list[str] = []
    assert run_batch(c, todo, log=logs.append, llm_factory=lambda *a: _mock(fn, ft)) == 3
    assert read_results(exp) == [] and not (exp / todo[1].key).exists()   # no row; item 2 never started
    assert sum(ft.slept) == pytest.approx(3600) and not (exp / "WAITING.json").exists()
    assert any("wait ceiling reached" in m and "no row written" in m for m in logs)
    assert any(m.startswith("PCH_WAIT state=stopped") for m in logs)
    assert read_experiment(exp)["wait_s"] == pytest.approx(3600)
    healthy = FakeTime()
    assert run_batch(c, todo, log=logs.append, llm_factory=lambda *a: _mock(ScriptPolicy(GENERIC), healthy)) == 0
    assert [r["status"] for r in read_results(exp)] == ["done", "done"]
    assert (exp / f"{todo[0].key}.incomplete-1").is_dir()


def test_persistent_400_exits_3_without_a_row(run_dir):
    from pcharness.llm import MockReply

    exp = run_dir / "eval" / "e1"
    ft = FakeTime()
    llm = _mock(lambda m: MockReply(kind="fatal", http_status=400, error="HTTP 400: bad request body"), ft)
    logs: list[str] = []
    assert run_batch(cfg(run_dir, max_requests=4), items(2), log=logs.append, llm_factory=lambda *a: llm) == 3
    assert read_results(exp) == [] and len(llm.requests) == 3 and ft.slept == [30, 60]
    assert any("keeps rejecting" in m and "harness problem" in m for m in logs)


def test_ctrl_c_during_wait_writes_no_row(run_dir):
    from pcharness.llm import MockReply

    exp = run_dir / "eval" / "e1"

    def interrupt(s):
        assert (exp / "WAITING.json").exists()
        raise KeyboardInterrupt
    llm = _mock(lambda m: MockReply(kind="retryable", http_status=503), FakeTime(interrupt))
    logs: list[str] = []
    assert run_batch(cfg(run_dir, max_requests=4), items(2), log=logs.append, llm_factory=lambda *a: llm) == 130
    assert read_results(exp) == [] and not (exp / "WAITING.json").exists()
    assert any("interrupted during" in m for m in logs)


def test_no_patient_restores_bounded_retries(run_dir):
    from pcharness.llm import MockReply

    ft = FakeTime()
    llm = _mock(lambda m: MockReply(kind="retryable", http_status=503), ft)
    assert run_batch(cfg(run_dir, max_requests=4, patient=False), items(1), log=lambda m: None,
                     llm_factory=lambda *a: llm) == 0
    r = read_results(run_dir / "eval" / "e1")[0]
    assert r["status"] == "api_failure" and r["attempts"] == 3 and r["infra_attempts"] == 0
    assert llm.wait_policy is None and len(ft.slept) == 2 and max(ft.slept) < 30   # short bounded backoff
    assert read_experiment(run_dir / "eval" / "e1")["patient"] is False


def test_cli_flags():
    ap = argparse.ArgumentParser()
    add_robustness_args(ap)
    a = ap.parse_args([])
    assert (a.no_patient, a.max_wait_h) == (False, 36.0)
    a = ap.parse_args(["--no-patient", "--max-wait-h", "2.5"])
    assert (a.no_patient, a.max_wait_h) == (True, 2.5)
    assert "PCH_WAIT" in ap.format_help() and "WAITING.json" in ap.format_help()


# ------------------------------------------------------------------------------------------------ directory lock
def _appender(exp_dir: str, wid: int, n: int) -> None:
    pad = "x" * 20000   # long lines: unlocked appends and repairs would interleave or cut them
    for i in range(n):
        append_result(exp_dir, {"run_key": f"w{wid}/{i}", "pad": pad})


def test_concurrent_appends_keep_every_row_intact(run_dir):
    ps = [mp.get_context("fork").Process(target=_appender, args=(str(run_dir), w, 40)) for w in range(6)]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
        assert p.exitcode == 0
    rows = read_results(run_dir)
    assert sorted(r["run_key"] for r in rows) == sorted(f"w{w}/{i}" for w in range(6) for i in range(40))
    assert not list(run_dir.glob("results.jsonl.corrupt-*"))


def _adder(exp_dir: str, n: int) -> None:
    for _ in range(n):
        update_experiment(exp_dir, lambda c: c.__setitem__("calls_charged_total", c.get("calls_charged_total", 0) + 1))


def test_update_experiment_loses_no_update_across_processes(run_dir):
    write_experiment(run_dir, {"format": "x", "calls_charged_total": 5})
    ps = [mp.get_context("fork").Process(target=_adder, args=(str(run_dir), 50)) for _ in range(4)]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    assert read_experiment(run_dir)["calls_charged_total"] == 205


def test_update_experiment_without_file_does_nothing(run_dir):
    assert update_experiment(run_dir, lambda c: c.__setitem__("a", 1)) == {}
    assert not (run_dir / expio.EXPERIMENT).exists()


def test_expio_imports_without_fcntl(monkeypatch):
    """Windows has no ``fcntl``: the module imports, and the lock falls back to ``msvcrt``."""
    import importlib

    monkeypatch.setitem(sys.modules, "fcntl", None)        # makes `import fcntl` raise ImportError
    mod = importlib.reload(expio)
    try:
        assert callable(mod.exp_lock)
    finally:
        monkeypatch.delitem(sys.modules, "fcntl")
        importlib.reload(expio)


# ------------------------------------------------------------------------------------------------ workers
class _FakePopen:
    made: list["_FakePopen"] = []
    codes: list[int] = []

    def __init__(self, args, env=None, start_new_session=False):
        self.args, self.env, self.new_session = args, env, start_new_session
        self.code = _FakePopen.codes[len(_FakePopen.made)]
        self.signals: list[int] = []
        _FakePopen.made.append(self)

    def poll(self):
        return None

    def send_signal(self, s):
        self.signals.append(s)

    def wait(self):
        return self.code


class _It:
    def __init__(self, key: str) -> None:
        self.key = key


def _wcfg(tmp: Path, workers: int):
    from pcharness.eval.bench import run as R

    return R.BenchRunConfig(exp="w", llm="openai:some-model", selection={"mode": "sample", "n": 1, "seed": 0},
                            benches=("scanqa",), out_root=tmp, workers=workers)


@pytest.mark.parametrize("codes,want", [([0, 0, 0], 0), ([0, 3, 0], 3), ([3, 130, 0], 130), ([0, 1, 0], 1)])
def test_run_workers_splits_keys_and_cap_and_aggregates_codes(run_dir, monkeypatch, codes, want):
    import subprocess

    from pcharness.eval.bench import run as R

    d = run_dir / "w"
    write_experiment(d, {"format": R.FORMAT, "calls_charged_total": 7})
    _FakePopen.made, _FakePopen.codes = [], codes
    monkeypatch.setattr(subprocess, "Popen", _FakePopen)
    monkeypatch.setenv("PCH_SESSION_ID", "shared")
    todo = [_It(f"scanqa/{i}") for i in range(8)]
    out = R.run_workers(_wcfg(run_dir, 3), todo, d, 100, ["--exp", "w", "--confirm-calls", "100", "--workers", "3"],
                        log=lambda m: None)
    assert out == want
    assert len(_FakePopen.made) == 3
    keys = [Path(p.args[p.args.index("--worker-keys") + 1]).read_text().split() for p in _FakePopen.made]
    assert keys == [[t.key for t in todo[k::3]] for k in range(3)]
    for k, p in enumerate(_FakePopen.made):
        a = p.args
        assert a[:3] == [sys.executable, "-m", "pcharness.eval.bench.run"]
        # argparse keeps the last value: each worker runs alone with its share of the cap
        assert a[len(a) - 1 - a[::-1].index("--workers") + 1] == "1"
        assert a[len(a) - 1 - a[::-1].index("--confirm-calls") + 1] == "33"
        assert a[a.index("--worker-tag") + 1] == f"w{k}"
        assert p.new_session and "PCH_SESSION_ID" not in p.env


def test_run_workers_refuses_a_cap_too_small_to_split(run_dir, monkeypatch):
    import subprocess

    from pcharness.eval.bench import run as R

    _FakePopen.made, _FakePopen.codes = [], [0, 0, 0]
    monkeypatch.setattr(subprocess, "Popen", _FakePopen)
    assert R.run_workers(_wcfg(run_dir, 3), [_It(str(i)) for i in range(5)], run_dir / "w", 2, [],
                         log=lambda m: None) == 2
    assert not _FakePopen.made


def test_run_workers_forwards_sigint_once_to_each_worker(run_dir, monkeypatch):
    import subprocess

    from pcharness.eval.bench import run as R

    class _Waits(_FakePopen):
        def wait(self):
            if self is _FakePopen.made[-1] and not self.signals:
                signal.raise_signal(signal.SIGINT)   # the parent gets Ctrl-C while waiting
            return 130 if self.signals else 0

    _FakePopen.made, _FakePopen.codes = [], [0, 0]
    monkeypatch.setattr(subprocess, "Popen", _Waits)
    before = signal.getsignal(signal.SIGINT)
    d = run_dir / "w"
    write_experiment(d, {"format": R.FORMAT})
    out = R.run_workers(_wcfg(run_dir, 2), [_It("a"), _It("b")], d, None, [], log=lambda m: None)
    assert out == 130
    assert [p.signals for p in _FakePopen.made] == [[signal.SIGINT], [signal.SIGINT]]
    assert signal.getsignal(signal.SIGINT) is before


def test_workers_flag_is_validated(run_dir):
    from pcharness.eval.bench import run as R

    logs: list[str] = []
    assert R.run_bench(_wcfg(run_dir, 9), [], log=logs.append) == 1 and "--workers must be 1..8" in logs[-1]
    assert R.run_bench(_wcfg(run_dir, 2), [], log=logs.append) == 1 and "needs the CLI arguments" in logs[-1]


# ------------------------------------------------------------------------------------------------ failures, budgets
def test_infra_failure_reruns_and_runner_exception_needs_retry_failed(run_dir):
    s = run_dir / "short.txt"
    s.write_text(GENERIC[0] + "\n", encoding="utf-8")
    c = cfg(run_dir, llm=f"mock:{s}")
    todo = items(1)
    exp = run_dir / "eval" / "e1"
    assert run_batch(c, todo, log=lambda m: None) == 0
    row = latest_rows(exp)[todo[0].key]
    # script exhausted = API failure (infra): a non-final api_failure row
    assert row["outcome"] == "failed" and row["status"] == "api_failure" and row["infra"] == "api_failure"
    logs: list[str] = []
    assert run_batch(c, todo, log=logs.append) == 0 and any("1 to run" in m for m in logs)  # re-run by default
    assert len(read_results(exp)) == 2
    # a runner exception (outcome failed, status done) re-runs only with --retry-failed
    append_result(exp, {**latest_rows(exp)[todo[0].key], "status": "done", "infra": None,
                        "reason": "runner: RuntimeError: boom"})
    logs.clear()
    assert run_batch(c, todo, log=logs.append) == 0 and any("0 to run" in m for m in logs)
    assert run_batch(cfg(run_dir, llm=c.llm, retry_failed=True), todo, log=logs.append) == 0
    assert any("1 to run" in m for m in logs[1:])


def test_runner_exception_is_recorded_as_failed(run_dir):
    def factory(item, mr, mi):
        raise RuntimeError("backend down")
    assert run_batch(cfg(run_dir), items(1), log=lambda m: None, llm_factory=factory) == 0
    row = read_results(run_dir / "eval" / "e1")[0]
    assert row["outcome"] == "failed" and "backend down" in row["error"]
    assert run_json(run_dir / "eval" / "e1", row["run_dir"])["outcome"]["outcome"] == "failed"


def test_session_budget_refusal_mid_episode_stops_and_resumes(run_dir):
    """One shared client whose session budget runs out mid-episode: outcome budget_refused (row not final, exit
    code 3); the resume renames the old run dir to ``<key>.incomplete-1`` and re-runs the episode."""
    from dataclasses import replace

    from pcharness.agent.backends import ScriptPolicy, run_budget
    from pcharness.llm import MockLLM, MockReply

    todo = items(2)
    pol, n = ScriptPolicy(GENERIC * 2), [0]

    def fn(messages):  # episode 1: 4 calls; episode 2: a retryable failure, then the retry uses the session's last call
        n[0] += 1
        return MockReply(kind="retryable") if n[0] == 5 else pol(messages)
    shared = MockLLM(fn, budget=replace(run_budget(6, 12), max_requests_per_session=6), max_attempts=2)
    c = cfg(run_dir, max_requests=6, patient=False)   # bounded retries: the charged retry spends the last call
    exp = run_dir / "eval" / "e1"
    assert run_batch(c, todo, log=lambda m: None, llm_factory=lambda *a: shared) == 3
    rows = read_results(exp)
    assert [r["status"] for r in rows] == ["done", "budget_refused"]
    assert (rows[1]["outcome"], rows[1]["reason"]) == ("budget_refused", "llm session budget exhausted")
    fresh = MockLLM(ScriptPolicy(GENERIC), budget=run_budget(6, 12), max_attempts=1)
    assert run_batch(c, todo, log=lambda m: None, llm_factory=lambda *a: fresh) == 0
    assert (exp / f"{todo[1].key}.incomplete-1" / "events.jsonl").exists()
    assert latest_rows(exp)[todo[1].key]["status"] == "done"


def test_budget_profile_is_scoped_to_its_prefix(run_dir, monkeypatch):
    """A budget profile (configs/llm.yaml budget.profiles) raises session/day limits only for experiments whose name
    starts with its exp_prefix; any other experiment is refused before a client is built."""
    from pcharness.agent.backends import apply_budget_profile
    from pcharness.llm import load_route

    shipped = Path(__file__).resolve().parents[3] / "configs" / "llm.yaml"
    conf = run_dir / "llm.yaml"
    conf.write_text(shipped.read_text(encoding="utf-8").replace(
        "  profiles: {}", "  profiles:\n    pilot:\n      exp_prefix: \"big-\"\n      max_calls_per_session: 420\n"
        "      max_calls_per_day: 1470"), encoding="utf-8")
    monkeypatch.setenv("PCH_LLM_CONFIG", str(conf))
    bcfg = load_route("openai:some-model")[1]
    up = apply_budget_profile(bcfg, "pilot", "big-run")
    assert up["max_calls_per_session"] == 420 and up["max_calls_per_day"] == 1470 and "profiles" not in up
    for bad in ("small-run", "pilot-big", None):
        with pytest.raises(ValueError, match="only for experiments named big-"):
            apply_budget_profile(bcfg, "pilot", bad)
    with pytest.raises(ValueError, match="unknown budget profile"):
        apply_budget_profile(bcfg, "anything", "big-x")
    logs: list[str] = []
    other = cfg(run_dir, exp="small-x", llm="openai:some-model", max_requests=4, budget_profile="pilot")
    assert run_batch(other, items(2), confirm_calls=8, log=logs.append) == 2 and any("refusing" in m for m in logs)
    assert run_batch(cfg(run_dir, exp="big-x", budget_profile="pilot"), items(2), log=logs.append) == 1  # live only
