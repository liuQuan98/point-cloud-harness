"""Controller: MockLLM episodes end to end through the view-model (worker thread + main-thread queue), step,
pause/resume, interrupt mid-request, approval, chat + hint (stale hint rejected), manual mode, subprocess fallback."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
from gui_helpers import FINAL, PICK, SAVE, controller, real_engine, wait_for

from pcharness.contracts import RunState
from pcharness.gui.controller import GuiConfig, MainThreadQueue, SessionController, make_gui_llm, poll_remote_events
from pcharness.gui.viewmodel import ReplayModel, WorkspaceModel
from pcharness.llm import MockReply

S = RunState


def _done(ctl):
    return lambda: ctl.model.finished and not ctl.busy


def test_mock_episode_end_to_end_and_replay_identical(run_dir):
    """Run in the GUI controller: every event reaches the model in order on the 'main thread'; replay of the run
    dir gives identical cards."""
    ctl, q = controller(run_dir, [PICK, SAVE, FINAL], task="ground the seed")
    assert set(ctl.controls().enabled()) == {"run", "step", "send", "manual", "settings"}
    main = threading.get_ident()
    applied_on: set[int] = set()
    ctl.on_change = lambda: applied_on.add(threading.get_ident())
    assert ctl.run()
    assert wait_for(_done(ctl), q)
    assert applied_on == {main}  # model updates only ever ran on the pumping thread
    m = ctl.model
    assert m.outcome["outcome"] == "answer" and list(m.cards) == ["o:0", "init:2", "a:1", "a:2", "a:3"]
    assert m.chat[0].text == "ground the seed"
    assert ctl.controls().enabled() == []
    ctl.close()
    assert ReplayModel(run_dir).model.cards_snapshot() == m.cards_snapshot()
    assert m.last_seq == ReplayModel(run_dir).events[-1].seq


def test_settings_fixed_after_start(run_dir):
    ctl, q = controller(run_dir, [FINAL.replace("sel:1", "sel:9")])
    ctl.configure(track="T0", effort="high")
    assert ctl.cfg.track == "T0"
    ctl.step()
    assert wait_for(lambda: not ctl.busy and ctl.model.state != S.IDLE, q)
    with pytest.raises(ValueError):
        ctl.configure(edit=True)
    assert ctl.engine.track == "T0" and ctl.agent.cfg.reasoning_effort == "high"
    ctl.close()


def test_step_by_step_then_run(run_dir):
    ctl, q = controller(run_dir, [PICK, SAVE, FINAL])
    ctl.step()
    assert wait_for(lambda: not ctl.busy and "a:1" in ctl.model.cards, q)
    assert ctl.model.cards["a:1"].observation_id is not None and ctl.model.state == S.RUNNING
    c = ctl.controls()
    assert c.step and c.run and c.pause and not c.settings
    ctl.step()
    assert wait_for(lambda: not ctl.busy and "a:2" in ctl.model.cards, q)
    assert "a:3" not in ctl.model.cards
    ctl.run()
    assert wait_for(_done(ctl), q) and ctl.model.outcome["outcome"] == "answer"
    ctl.close()


def test_pause_resume_and_step_from_paused(run_dir):
    slow = [MockReply(text=x, delay_s=0.3) for x in (PICK, SAVE, FINAL)]
    ctl, q = controller(run_dir, slow)
    ctl.run()
    assert wait_for(lambda: ctl.model.llm_in_flight, q)
    ctl.pause()  # while the request is in flight: PAUSED at once (no action executing); the reply is held
    assert wait_for(lambda: ctl.model.state == S.PAUSED, q)
    c = ctl.controls()
    assert c.resume and c.cancel and not c.pause
    time.sleep(0.5)
    q.pump()
    assert ctl.model.state == S.PAUSED and not ctl.model.finished
    assert not ctl.model.llm_in_flight and "a:1" not in ctl.model.cards  # the reply arrived and is held
    ctl.resume()
    assert wait_for(_done(ctl), q) and ctl.model.outcome["outcome"] == "answer"
    ctl.close()


def test_step_from_paused_pauses_again(run_dir):
    ctl, q = controller(run_dir, [PICK, SAVE, FINAL])
    ctl.step()
    assert wait_for(lambda: not ctl.busy and "a:1" in ctl.model.cards, q)
    ctl.pause()
    assert wait_for(lambda: ctl.model.state == S.PAUSED, q)
    assert ctl.controls().step
    ctl.step()
    assert wait_for(lambda: not ctl.busy and ctl.model.cards.get("a:2") is not None
                    and ctl.model.state == S.PAUSED, q)
    ctl.close()


def test_interrupt_mid_request(run_dir):
    """Cancel while the model request is in flight: the request is aborted, the late reply never executes, the
    run ends CANCELLED, and the GUI thread never blocks."""
    ctl, q = controller(run_dir, [MockReply(text=PICK, delay_s=20.0), SAVE, FINAL])
    ctl.run()
    assert wait_for(lambda: ctl.model.llm_in_flight, q)
    t0 = time.monotonic()
    ctl.cancel()
    assert time.monotonic() - t0 < 0.2  # the call returns at once
    assert wait_for(_done(ctl), q, timeout=10)
    m = ctl.model
    assert m.state == S.CANCELLED and m.outcome["outcome"] == "cancelled"
    assert "a:1" not in m.cards and not m.llm_in_flight
    assert any("cancelled" in c.text for c in m.chat if c.role == "system")
    assert time.monotonic() - t0 < 10
    ctl.close()


def test_approve_from_gui(run_dir):
    ctl, q = controller(run_dir, [PICK, SAVE, 'edit.delete {"handle":"sel:1"}', FINAL], edit=True)
    ctl.run()
    assert wait_for(lambda: ctl.model.pending_approval is not None, q)
    c = ctl.controls()
    assert c.approve and c.deny and ctl.model.state == S.WAITING_FOR_APPROVAL
    assert ctl.model.cards["a:3"].status == "awaiting_approval"
    assert ctl.decide(True)
    assert wait_for(_done(ctl), q)
    assert ctl.model.cards["a:3"].status == "ok" and ctl.model.scene_rev == 1
    assert not ctl.decide(True)  # nothing pending any more
    ctl.close()


def test_deny_from_gui(run_dir):
    ctl, q = controller(run_dir, [PICK, SAVE, 'edit.delete {"handle":"sel:1"}', FINAL], edit=True)
    ctl.run()
    assert wait_for(lambda: ctl.model.pending_approval is not None, q)
    assert ctl.decide(False)
    assert wait_for(_done(ctl), q)
    assert ctl.model.cards["a:3"].error_code == "APPROVAL_DENIED" and ctl.model.scene_rev == 0
    ctl.close()


def test_chat_message_reaches_next_observation(run_dir):
    ctl, q = controller(run_dir, [PICK, SAVE, FINAL])
    assert ctl.send("look left") is None  # before the run: queued for o:0
    ctl.step()
    assert wait_for(lambda: not ctl.busy and "a:1" in ctl.model.cards, q)
    assert ctl.send("now save it") is None
    ctl.run()
    assert wait_for(_done(ctl), q)
    obs = [e for e in ReplayModel(run_dir).events if e.type.value == "observation"]
    texts = [[h["text"] for h in (e.payload.get("human_input") or [])] for e in obs]
    assert texts[0] == ["look left"] and ["now save it"] in texts[2:]
    assert [c.text for c in ctl.model.chat if c.role == "human"] == ["look left", "now save it"]
    ctl.close()


def test_hint_bound_to_snapshot_and_stale_hint_rejected(run_dir):
    """Ctrl+click hint on the real stack: picked exactly against the human-view snapshot, delivered with its view
    record; after an approved edit (scene_rev changes) a hint from the old snapshot is rejected."""
    from pcharness.gui.hints import pick_hint, snapshot_human_view
    from pcharness.render import cameras

    lines = ['select.pick {"render_id":"r:1","pixel":[320,239],"radius_px":8}',
             'select.save {"source":"prev:1","name":"seed"}', 'edit.delete {"handle":"sel:1"}',
             'answer.final {"answer":"x","grounding":[],"confidence":0.1,"limitations":"t","abstain":true}']
    ctl, q = controller(run_dir, lines, engine=real_engine("boxes3"), edit=True)
    ctl.step()
    assert wait_for(lambda: not ctl.busy and "a:1" in ctl.model.cards, q)
    st = ctl.engine.store.state
    human = cameras.preset(st, "oblique", width=800, height=600)
    snap = snapshot_human_view(st, human)
    ys, xs = np.nonzero(snap.ids >= 0)
    px = (int(xs[len(xs) // 2]), int(ys[len(ys) // 2]))
    hint = pick_hint(snap, px, st)
    assert hint is not None and hint.pick.status == "exact" and hint.scene_rev == 0
    assert int(hint.point_ids[0]) == int(snap.ids[px[1], px[0]])
    assert hint.view_record["camera"]["width"] == 800 and hint.view_record["source"] == "human_view"
    assert ctl.send("this one", hint) is None
    ctl.step()  # save; the hint reaches this observation
    assert wait_for(lambda: not ctl.busy and "a:2" in ctl.model.cards, q)
    hi = [h for c in ctl.model.chat if c.role == "human" for h in [c.hint] if h]
    assert hi and hi[0]["n_points"] == 1 and hi[0]["view_record"]["scene_rev"] == 0
    stale = pick_hint(snap, px, st)  # a second hint from the same (rev 0) snapshot, still pending
    ctl.run()  # edit.delete -> approval
    assert wait_for(lambda: ctl.model.pending_approval is not None, q)
    ctl.decide(True)
    assert wait_for(_done(ctl), q) and ctl.model.scene_rev == 1
    err = ctl.send("and this", stale)
    assert err is not None and "scene_rev 0" in err and "scene_rev 1" in err
    assert [c.text for c in ctl.model.chat if c.role == "human"] == ["this one"]
    # the engine also rejects it (a hint that passes the GUI check but whose view record is
    # stale, e.g. a race); the controller reports the message and sends nothing
    from dataclasses import replace

    pending = ctl.engine.human_pending
    err = ctl.send("and that", replace(stale, scene_rev=1))
    assert err is not None and "stale hint" in err and ctl.engine.human_pending == pending
    assert [c.text for c in ctl.model.chat if c.role == "human"] == ["this one"] and err in ctl.notices
    ctl.close()


def test_manual_mode_same_engine_path(run_dir):
    ctl, q = controller(run_dir, None)
    assert not ctl.controls().run and ctl.controls().manual
    ctl.manual(PICK)
    assert wait_for(lambda: not ctl.busy and len(ctl.model.cards) >= 2, q)
    ctl.manual('{"tool":"select.save","args":{"source":"prev:1","name":"m"}}')
    assert wait_for(lambda: not ctl.busy and "m:2" in ctl.model.cards, q)
    m = ctl.model
    assert m.cards["m:1"].actor == "human" and m.cards["m:1"].tool == "select.pick"
    assert m.cards["m:2"].created == ["sel:1"]
    assert not ctl.controls().run and ctl.mode == "manual"
    with pytest.raises(RuntimeError):
        ctl._ensure_engine("agent")
    ctl.end_manual()
    assert wait_for(lambda: m.finished, q)
    ctl.close()


def test_new_run_resets(run_dir):
    ctl, q = controller(run_dir / "a", [FINAL.replace("sel:1", "sel:9")])
    ctl.cfg = ctl.cfg.__class__(**{**ctl.cfg.__dict__, "run_dir": str(run_dir / "a")})
    ctl._first_run_dir = str(run_dir / "a")
    ctl.run()
    assert wait_for(_done(ctl), q)
    ctl._first_run_dir = str(run_dir / "b")
    assert ctl.new_run()
    q.pump()
    assert ctl.engine is None and ctl.model.cards == {} and ctl.controls().settings
    ctl.close()


def test_gui_mock_llm_delay_is_cancellable(run_dir):
    script = run_dir / "s.txt"
    script.write_text(PICK + "\n")
    llm = make_gui_llm(f"mock:{script}", max_requests=3, max_images=3, mock_delay_s=5.0)
    from pcharness.llm import CancelToken, GenConfig, Message

    tok = CancelToken()
    threading.Timer(0.1, tok.cancel).start()
    t0 = time.monotonic()
    resp = llm.complete([Message("user", "hi")], GenConfig(), run_id="x", cancel_token=tok)
    assert resp.status == "cancelled" and time.monotonic() - t0 < 2


def test_live_notice_only_for_live_routes(run_dir):
    ctl = SessionController(GuiConfig(scene="fake", llm="openai:some-model", max_requests=7), MainThreadQueue())
    assert "at most 7 API calls" in ctl.live_notice()  # no client is constructed by asking
    assert SessionController(GuiConfig(scene="fake", llm="mock:x"), MainThreadQueue()).live_notice() is None


def test_default_engine_factory_on_fake_scene(run_dir):
    """The CLI's builder path (``pch gui --scene fake``) with the scripted LLM."""
    from gui_helpers import script_llm

    q = MainThreadQueue()
    ctl = SessionController(GuiConfig(scene="fake", llm="mock:x", run_dir=str(run_dir)), q,
                            llm_factory=script_llm([PICK, SAVE, FINAL]))
    ctl.run()
    assert wait_for(_done(ctl), q) and ctl.model.outcome["outcome"] == "answer"
    assert (run_dir / "events.jsonl").exists()
    ctl.close()


def test_subprocess_fallback_feeds_view_model(run_dir):
    """Message API in a subprocess (EngineClient): polled events build the same kind of cards."""
    from pcharness.runtime import EngineClient
    from pcharness.runtime.fakes import make_fake_engine

    client = EngineClient.spawn(make_fake_engine, run_dir=str(run_dir), track="T1")
    try:
        m = WorkspaceModel(run_dir)
        client.initial_observation("remote")
        client.execute({"protocol": "pch/1", "action_id": "m:1", "observation_id": "o:0", "tool": "select.pick",
                        "args": {"render_id": "r:1", "pixel": [320, 240]}}, actor="human")
        assert poll_remote_events(client, m) > 5
        assert poll_remote_events(client, m) == 0
        assert m.cards["m:1"].status == "ok" and m.cards["m:1"].created == ["prev:1"]
    finally:
        client.close()


DEMO_SCRIPT = [
    'view.orbit {"d_yaw_deg":45,"d_pitch_deg":10}',
    'candidate.propose {"scale":"coarse"}',
    'candidate.inspect {"handles":["ps:1/c:1"]}',
    'select.save {"source":"ps:1/c:1","name":"candidate 1","label":"furniture","confidence":0.4}',
    'view.preset {"preset":"oblique","focus":"obj:1"}',
    'edit.transform {"handle":"obj:1","translate":[0.3,0,0]}',
    'view.preset {"preset":"top","projection":"ortho"}',
    'answer.final {"answer":"Candidate 1 (obj:1), moved 0.3 m along +x after approval.","grounding":[{"handle":'
    '"obj:1","role":"target"}],"confidence":0.4,"limitations":"Scripted mock episode; nothing was verified."}']


def test_mock_demo_script_runs_on_synthetic_scene(run_dir):
    """A mock episode with an edit through the CLI builder on table_chairs: every action succeeds, the transform
    waits for approval, the run ends with an answer."""
    q = MainThreadQueue()
    script = run_dir / "demo_mock.txt"
    script.write_text("\n".join(DEMO_SCRIPT) + "\n", encoding="utf-8")
    cfg = GuiConfig(scene="synthetic:table_chairs", llm=f"mock:{script}", edit=True, task="demo", mock_delay_s=0.0,
                    run_dir=str(run_dir))
    ctl = SessionController(cfg, q)
    ctl.run()
    assert wait_for(lambda: ctl.model.pending_approval is not None, q, timeout=120)
    assert ctl.model.pending_approval.kind == "points.transform"
    ctl.decide(True)
    assert wait_for(_done(ctl), q, timeout=120)
    m = ctl.model
    assert m.outcome["outcome"] == "answer" and m.scene_rev == 1
    assert [c.status for c in m.card_list()] == ["ok"] * len(m.cards) and len(m.cards) == 9   # composite o:0
    assert len(m.trail) >= 8
    ctl.close()
