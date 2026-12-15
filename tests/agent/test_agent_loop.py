"""Agent loop on the fake engine with MockLLM / ScriptedReplayLLM (no network, no LLMClient).

Covers the acceptance list: happy episode, invalid JSON then recovery, bad handle then recovery, stale render
then recovery, repeated failure, budget exhaustion -> no_answer, cancel in flight (no state change, late text
discarded), pause/resume, human input in the next observation (queued and interrupting), image eviction, truncation,
replay to an identical event sequence, and ``pch replay`` reproducing the live printout.
"""

from __future__ import annotations

import io
import threading
import time

import pytest
from ag_helpers import FINAL, PICK, SAVE, TOP, events, fake_agent, observations, of_type

from pcharness.cli.printer import EventPrinter
from pcharness.llm import ImagePart, MockReply, ScriptedReplayLLM


@pytest.fixture(autouse=True)
def _no_live_llm(monkeypatch):
    import pcharness.llm.client as client

    def boom(*a, **k):
        raise AssertionError("LLMClient must not be constructed in agent tests")
    monkeypatch.setattr(client.LLMClient, "__init__", boom)


def test_happy_episode(run_dir):
    agent, llm = fake_agent(run_dir, [TOP, PICK, SAVE, FINAL])
    out = agent.run("find the thing", max_requests=8)
    assert (out.state, out.outcome, out.reason) == ("FINISHED", "answer", "answer.final")
    assert out.requests == out.turns == 4 and out.protocol_errors == []
    assert (run_dir / "artifacts" / "answer.json").exists() and (run_dir / "artifacts" / "grounding_target_1.npy").exists()
    first = llm.requests[0]
    assert first[0].role == "system" and "## H. Worked examples" in first[0].text()
    assert first[1].role == "user" and first[1].text().startswith("TASK: find the thing")
    assert '"observation_id":"o:0"' in first[1].text() and '"scene_card"' in first[1].text()
    assert '"observation_id":"o:1"' in first[1].text()  # the second initial view (oblique)
    assert [m.role for m in llm.requests[-1]] == ["system", "user"] + ["assistant", "user"] * 3
    assert all(g.reasoning_effort == "medium" and g.max_completion_tokens == 16000 for g in llm.gens)
    types = [e["type"] for e in events(run_dir)]
    assert types.count("llm_request") == types.count("llm_response") == 4 and types[-1] == "run_finished"
    resp = of_type(run_dir, "llm_response")[0]["payload"]
    assert set(resp) == {"status", "text", "usage", "latency_s", "attempts", "request_hash", "finish_reason",
                         "cached", "error", "model", "images"}


def test_invalid_json_then_recovery(run_dir):
    agent, llm = fake_agent(run_dir, [TOP, "Let me look at the scene first.", PICK, SAVE, FINAL])
    out = agent.run("t", max_requests=8)
    assert out.outcome == "answer"
    assert [e["code"] for e in out.protocol_errors] == ["INVALID_JSON"]  # prose with no JSON object
    err_obs = observations(run_dir)[3]
    assert err_obs["status"] == "error" and err_obs["state_changed"] is False
    # the corrective observation is in the next request, after the verbatim invalid reply
    req = llm.requests[2]
    assert req[-2].role == "assistant" and req[-2].text() == "Let me look at the scene first."
    assert err_obs["error"]["code"] in req[-1].text()


def test_prose_around_action_then_recovery(run_dir):
    prose = ('I will look from the top. {"protocol":"pch/1","action_id":"a:1","observation_id":"o:1",'
             '"tool":"view.preset","args":{"preset":"top"}}')
    agent, _ = fake_agent(run_dir, [prose, TOP, PICK, SAVE, FINAL])
    out = agent.run("t", max_requests=8)
    assert out.outcome == "answer" and [e["code"] for e in out.protocol_errors] == ["PROSE_OUTSIDE_JSON"]


def test_bad_handle_then_recovery(run_dir):
    bad = 'select.save {"source":"prev:9","name":"s"}'
    agent, _ = fake_agent(run_dir, [TOP, PICK, bad, SAVE, FINAL])
    out = agent.run("t", max_requests=8)
    assert out.outcome == "answer" and [e["code"] for e in out.protocol_errors] == ["UNKNOWN_HANDLE"]


def test_stale_render_then_recovery(run_dir):
    # a geometry edit (approved delete) makes r:3 stale; the stale pick fails; a fresh view recovers
    stale_pick = 'select.pick {"render_id":"r:3","pixel":[320,240]}'
    script = [TOP, PICK, SAVE, 'edit.delete {"handle":"sel:1"}', stale_pick, TOP,
              'select.pick {"render_id":"r:4","pixel":[300,200]}', 'select.save {"source":"prev:2","name":"t"}',
              'answer.final {"answer":"x","grounding":[{"handle":"sel:2","role":"target"}],"confidence":0.5,'
              '"limitations":"mock"}']
    agent, _ = fake_agent(run_dir, script, edit=True, approval="approve", max_requests=12)
    out = agent.run("t", max_requests=12)
    assert [e["code"] for e in out.protocol_errors] == ["STALE_RENDER"]
    assert out.outcome == "answer" and agent.engine.store.state.rev == 1


def test_two_consecutive_invalid_replies_end_the_run(run_dir):
    agent, _ = fake_agent(run_dir, [TOP, "prose one", '{"protocol":"pch/1"}', FINAL])
    out = agent.run("t", max_requests=8)
    assert (out.state, out.outcome) == ("FINISHED", "no_answer") and out.reason.startswith("REPEATED_FAILURE")
    assert out.turns == 3


def test_identical_failures_end_the_run_in_the_engine(run_dir):
    # the same tool, args and error twice (ScriptPolicy gives fresh action_ids, which do not count as different)
    bad = 'select.save {"source":"prev:9","name":"s"}'
    agent, _ = fake_agent(run_dir, [bad, bad, FINAL])
    out = agent.run("t", max_requests=8)
    assert out.outcome == "no_answer" and out.reason == "REPEATED_FAILURE" and out.turns == 2


def test_budget_exhaustion_gives_no_answer(run_dir):
    agent, llm = fake_agent(run_dir, [TOP] * 10)
    out = agent.run("t", max_requests=4)
    assert (out.state, out.outcome) == ("FINISHED", "no_answer")
    assert out.reason.startswith("FINALIZATION_RESERVE") and out.requests == 4
    budgets = [o["budget"] for o in observations(run_dir)]
    assert budgets[0]["requests_left"] == 4 and budgets[0]["warn"] is None
    assert [b["requests_left"] for b in budgets[1:]] == [4, 3, 2, 1]
    assert [b["warn"] for b in budgets[2:]] == ["LOW_BUDGET", "LOW_BUDGET", "FINALIZATION_RESERVE"]
    assert budgets[-1]["must_finalize"] is True
    rej = of_type(run_dir, "action_rejected")[-1]["payload"]
    assert rej == {"stage": "budget", "code": "BUDGET_EXHAUSTED",
                   "message": "must_finalize was set and the reply was not answer.final"}
    assert len(llm.requests) == 4  # nothing sent beyond the budget


def test_final_answer_under_must_finalize(run_dir):
    agent, _ = fake_agent(run_dir, [PICK.replace("r:3", "r:1"), SAVE, FINAL])
    out = agent.run("t", max_requests=3)
    assert out.outcome == "answer" and observations(run_dir)[-2]["budget"]["must_finalize"] is True


def test_zero_budget_sends_nothing(run_dir):
    agent, llm = fake_agent(run_dir, [TOP])
    out = agent.run("t", max_requests=0)
    assert out.outcome == "no_answer" and out.requests == 0 and llm.requests == []


def test_session_budget_from_the_ledger_stops_before_sending(run_dir):
    from dataclasses import replace

    agent, llm = fake_agent(run_dir, [TOP])
    llm.budget = replace(llm.budget, max_requests_per_session=0)  # e.g. the session's 200 calls are used up
    out = agent.run("t", max_requests=5)
    # the session budget (not the run's) -> budget_refused
    assert (out.outcome, out.reason) == ("budget_refused", "llm session budget exhausted")
    assert out.requests == 0 and llm.requests == []
    assert observations(run_dir)[0]["budget"]["requests_left"] == 0


def test_session_budget_exhausted_mid_episode(run_dir):
    """A retry uses up the pcharness.llm session budget mid-episode -> the run ends budget_refused (reason names the
    session budget) with exit code 5."""
    from dataclasses import replace

    from pcharness.cli.session import EXIT_BUDGET, exit_code

    agent, llm = fake_agent(run_dir, [MockReply(kind="retryable"), TOP, TOP, FINAL])
    llm.max_attempts = 2
    llm.budget = replace(llm.budget, max_requests_per_session=2)
    out = agent.run("t", max_requests=8)
    assert (out.state, out.outcome, out.reason) == ("FINISHED", "budget_refused", "llm session budget exhausted")
    # the retry is charged to the session (which then refuses) but not to the run's requests
    assert out.turns == 1 and out.requests == 1 and out.attempts == 2 and len(llm.requests) == 2
    assert exit_code(agent.engine.outcome) == EXIT_BUDGET == 5
    fin = of_type(run_dir, "run_finished")[-1]["payload"]
    assert (fin["outcome"], fin["reason"]) == ("budget_refused", "llm session budget exhausted")
    agent.engine.close()


@pytest.mark.parametrize("err,expect", [
    ("session request budget exhausted (200)", ("budget_refused", "llm session budget exhausted")),
    ("daily request budget exhausted (400); previous attempt: 503", ("budget_refused", "llm day budget exhausted")),
    ("run request budget exhausted (5)", ("no_answer", "request budget exhausted")),
])
def test_llm_refusal_reasons(run_dir, err, expect):
    from pcharness.cli.session import EXIT_BUDGET, EXIT_NO_ANSWER, exit_code
    from pcharness.llm import LLMResponse

    agent, llm = fake_agent(run_dir, [TOP])
    real = llm.complete
    calls = []

    def complete(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            return real(*a, **k)
        return LLMResponse("budget_exhausted", None, {}, 0.0, 0, "h", error=err)
    llm.complete = complete
    out = agent.run("t", max_requests=5)
    assert (out.outcome, out.reason) == expect and out.turns == 1
    assert exit_code(agent.engine.outcome) == (EXIT_BUDGET if expect[0] == "budget_refused" else EXIT_NO_ANSWER)


def test_llm_budget_refusal_maps_to_budget_refused(run_dir):
    from pcharness.cli.session import EXIT_BUDGET, exit_code
    from pcharness.llm import LLMResponse

    agent, llm = fake_agent(run_dir, [TOP])
    llm.complete = lambda *a, **k: LLMResponse("budget_exhausted", None, {}, 0.0, 0, "h", error="refused")
    out = agent.run("t", max_requests=5)
    assert (out.outcome, out.reason, out.requests) == ("no_answer", "budget refused", 0)
    assert exit_code(agent.engine.outcome) == EXIT_BUDGET


def test_image_budget_limits_attached_images(run_dir):
    agent, llm = fake_agent(run_dir, [TOP, TOP, FINAL], max_images=1)
    agent.run("t", max_requests=5, max_images=1)
    obs = observations(run_dir)
    assert [len(o["images"]) for o in obs[:2]] == [1, 0]  # o:1 (oblique) gets no image: budget 1 used by o:0
    assert obs[2]["status"] == "error" and obs[2]["error"]["code"] == "BUDGET_EXHAUSTED"


def test_api_failure_fails_the_run(run_dir):
    agent, _ = fake_agent(run_dir, [MockReply(kind="fatal")])
    out = agent.run("t")
    assert (out.state, out.outcome) == ("FAILED", "failed") and out.requests == 1


def test_truncation_reported_not_repaired(run_dir):
    partial = '{"protocol":"pch/1","action_id":"a:1","observation_id":"o:1","tool":"view.pre'
    agent, llm = fake_agent(run_dir, [MockReply(text=partial, status="truncated"), TOP, PICK, SAVE, FINAL])
    out = agent.run("t", max_requests=8)
    assert out.outcome == "answer" and out.protocol_errors[0]["code"] == "INVALID_JSON"
    w = [e["payload"] for e in of_type(run_dir, "warning") if e["payload"].get("code") == "LLM_TRUNCATED"]
    assert w and w[0]["finish_reason"] == "length"
    assert of_type(run_dir, "llm_response")[0]["payload"]["status"] == "truncated"
    assert "HARNESS NOTE: your previous reply was cut off" in llm.requests[1][-1].text()


def test_cancel_in_flight_discards_late_text(run_dir):
    slow_save = MockReply(text=SAVE, delay_s=5.0)
    agent, llm = fake_agent(run_dir, [TOP, PICK, slow_save, FINAL])
    agent.start("t", 8)
    assert agent.step() and agent.step()
    rev = (agent.engine.store.state.rev, agent.engine.store.state.membership_rev)
    timer = threading.Timer(0.3, agent.cancel)
    timer.start()
    t0 = time.monotonic()
    assert agent.step() is False
    assert time.monotonic() - t0 < 4.0
    assert agent.engine.state.value == "CANCELLED"
    assert (agent.engine.store.state.rev, agent.engine.store.state.membership_rev) == rev
    ev = events(run_dir)
    last_resp = [e for e in ev if e["type"] == "llm_response"][-1]["payload"]
    assert last_resp["status"] == "cancelled" and last_resp["text"] is None
    assert not [e for e in ev if e["type"] == "action_proposed" and "select.save" in str(e["payload"]["raw"])]
    assert ev[-1]["type"] == "run_finished" and ev[-1]["payload"]["outcome"] == "cancelled"
    assert agent.outcome().state == "CANCELLED"


def test_pause_after_step_then_resume(run_dir):
    agent, llm = fake_agent(run_dir, [TOP, MockReply(text=PICK, delay_s=0.4), SAVE, FINAL])
    result = {}
    th = threading.Thread(target=lambda: result.setdefault("out", agent.run("t", max_requests=8)))
    th.start()
    deadline = time.monotonic() + 5
    while len(llm.requests) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    agent.request_pause()  # during the slow request: takes effect after this step
    while agent.engine.state.value != "PAUSED" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert agent.engine.state.value == "PAUSED"
    n = len(llm.requests)
    time.sleep(0.3)
    assert len(llm.requests) == n == 2  # no request while paused; the paused step's action was executed
    assert observations(run_dir)[-1]["result"].get("preview") == "prev:1"
    agent.resume()
    th.join(10)
    assert result["out"].outcome == "answer"
    states = [e["payload"]["to"] for e in of_type(run_dir, "run_state")]
    assert "PAUSED" in states and states[-1] == "FINISHED"


def test_human_input_in_next_observation(run_dir):
    holder = {}

    def script(messages):
        n = len(holder.setdefault("seen", []))
        holder["seen"].append(messages)
        if n == 1:  # a message arrives while the model is thinking about its second reply
            holder["agent"].inject_human("the target is near the window")
        return holder["pol"].reply([TOP, PICK, SAVE, FINAL][n], messages)
    from pcharness.agent import ScriptPolicy

    holder["pol"] = ScriptPolicy([])
    agent, llm = fake_agent(run_dir, script)
    holder["agent"] = agent
    out = agent.run("t", max_requests=8)
    assert out.outcome == "answer"
    obs = observations(run_dir)
    with_human = [o for o in obs if o.get("human_input")]
    assert len(with_human) == 1 and with_human[0]["observation_id"] == "o:3"
    assert with_human[0]["human_input"][0]["text"] == "the target is near the window"
    assert "the target is near the window" in llm.requests[2][-1].text()
    assert out.requests == 4  # no extra request


def test_human_input_interrupts_and_resends(run_dir):
    from pcharness.agent import PromptConfig

    agent, llm = fake_agent(run_dir, [TOP, MockReply(text=PICK, delay_s=5.0), PICK, SAVE, FINAL],
                            cfg=PromptConfig(interrupt_on_human=True))
    agent.start("t", 8)
    assert agent.step()
    threading.Timer(0.3, lambda: agent.inject_human("stop, look left")).start()
    t0 = time.monotonic()
    assert agent.step()  # the interrupted request; an unsolicited observation is appended
    assert time.monotonic() - t0 < 4.0
    obs = observations(run_dir)
    assert obs[-1]["action_id"] is None and obs[-1]["human_input"][0]["text"] == "stop, look left"
    while agent.step():
        pass
    out = agent.outcome()
    assert out.outcome == "answer" and out.requests == 5 and out.turns == 4
    roles = [m.role for m in llm.requests[2]]
    assert roles == ["system", "user", "assistant", "user"]  # the unsolicited obs joins the last user turn
    assert "stop, look left" in llm.requests[2][-1].text() and "HARNESS NOTE" in llm.requests[2][-1].text()


def test_image_eviction_keeps_three_observations(run_dir):
    agent, llm = fake_agent(run_dir, [TOP] * 7 + [FINAL.replace("sel:1", "sel:1")], max_requests=12, keep_last=3)
    agent.run("t", max_requests=12)
    req6 = llm.requests[5]  # the request sent at step 6
    user_parts = [p for m in req6 if m.role == "user" for p in m.parts()]
    imgs = [p for p in user_parts if isinstance(p, ImagePart)]
    tags = [p.text for p in user_parts if not isinstance(p, ImagePart) and p.text.startswith("[image ")]
    kept = [t for t in tags if not t.startswith("[image r:")]
    evicted = [t for t in tags if " evicted: " in t]
    assert len(imgs) == len(kept) <= 3 * 2 and len(imgs) == 3  # 1 image per view.preset observation
    assert evicted and evicted[0].startswith("[image r:1 evicted: clean, ortho, eye [")
    # each observation carries at most 2 images
    for b in agent.conv.blocks():
        assert len(b.images) <= 2


def test_replay_reproduces_event_sequence(run_dir):
    agent, _ = fake_agent(run_dir / "a", [TOP, "oops", PICK, SAVE, FINAL])
    agent.run("t", max_requests=8)
    agent.engine.close()
    from pcharness.agent import Agent, ImageRetention, PromptConfig
    from pcharness.agent.backends import run_budget
    from pcharness.runtime.fakes import make_fake_engine

    eng = make_fake_engine(run_dir / "b")
    replay = ScriptedReplayLLM(run_dir / "a", strict=True, model="mock", image_detail=None,
                               budget=run_budget(8, 12), max_attempts=1)
    out = Agent(eng, replay, PromptConfig(), ImageRetention()).run("t", max_requests=8)
    eng.close()
    assert out.outcome == "answer"

    def norm(evs):
        out = []
        for e in evs:
            p = dict(e["payload"])
            p.pop("latency_s", None)
            if e["type"] == "llm_response":
                p.pop("model", None)
            out.append((e["seq"], e["type"], e["action_id"], p))
        return out
    a, b = norm(events(run_dir / "a")), norm(events(run_dir / "b"))
    assert len(a) == len(b) and a == b


def test_transcript_replays_through_pch_replay(run_dir, capsys):
    from pcharness.cli.main import main

    agent, _ = fake_agent(run_dir, [TOP, "nope", PICK, SAVE, FINAL])
    buf = io.StringIO()
    agent.engine.bus.subscribe(EventPrinter(buf), lossless=True)
    agent.run("t", max_requests=8)
    agent.engine.close()
    assert main(["replay", str(run_dir)]) == 0
    assert capsys.readouterr().out == buf.getvalue()
    assert "[llm] request" in buf.getvalue() and "[run] finished FINISHED outcome=answer" in buf.getvalue()


def test_initial_cutaway_sets_crop_before_o0(run_dir):
    """``"cutaway": "auto"`` on the first initial view crops to the extent with auto cutaway before ``o:0`` (default
    initial views), recorded in run.json and as a view_changed after run_started."""
    agent, _ = fake_agent(run_dir, [FINAL])
    agent.start("find the thing", max_requests=2)
    eng = agent.engine
    assert eng.initial_cutaway and eng.view.cutaway is not None and eng.view.cutaway.mode == "auto"
    assert eng.view.crop is not None
    types = [e["type"] for e in events(run_dir)]
    assert types.index("run_started") < types.index("view_changed") < types.index("observation")
    assert eng.initial_view == {"tool": "view.preset", "args": {"preset": "top", "projection": "ortho"}}


def test_initial_cutaway_only_on_first_view(run_dir):
    agent, _ = fake_agent(run_dir, [FINAL])
    with pytest.raises(ValueError, match="only the first view"):
        agent.start("x", initial_views=[{"preset": "top"}, {"preset": "oblique", "cutaway": "auto"}])


def test_no_cutaway_without_the_key(run_dir):
    agent, _ = fake_agent(run_dir, [FINAL])
    agent.start("x", initial_views=[{"preset": "top", "projection": "ortho"}])
    assert not agent.engine.initial_cutaway and agent.engine.view.cutaway is None
