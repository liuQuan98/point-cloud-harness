"""View-model: event stream -> cards, controls per RunState, approval card, replay equality, agent view mode."""

from __future__ import annotations

import json

import pytest
from gui_helpers import FINAL, PICK, SAVE, agent_episode, fake_engine

from pcharness.contracts import Event, RunState
from pcharness.gui.viewmodel import AgentViewMode, ReplayModel, WorkspaceModel, controls_for, wrap
from pcharness.runtime import AskHuman

S = RunState


def _events(run_dir):
    return [Event.from_dict(json.loads(x)) for x in (run_dir / "events.jsonl").read_text().splitlines() if x.strip()]


def test_event_stream_to_cards(run_dir):
    agent_episode(run_dir, fake_engine, [PICK, SAVE, FINAL])
    m = WorkspaceModel(run_dir).apply_all(_events(run_dir))
    keys = list(m.cards)
    assert keys == ["o:0", "init:2", "a:1", "a:2", "a:3"]
    init = m.cards["o:0"]
    assert init.observation_id == "o:0" and init.renders == ["r:1"] and init.status == "ok"
    assert [im.render_id for im in init.images] == ["r:1"] and init.images[0].path.endswith("r0001_clean.png")
    assert "CROP_ACTIVE" in init.warnings or init.warnings == []  # fakes may not warn; never crashes
    pick, save, final = m.cards["a:1"], m.cards["a:2"], m.cards["a:3"]
    assert (pick.tool, pick.status, pick.created, pick.observation_id) == ("select.pick", "ok", ["prev:1"], "o:2")
    assert pick.args == {"render_id": "r:1", "pixel": [320, 240]} and pick.actor == "agent"
    assert save.created == ["sel:1"] and save.state_changed
    assert final.tool == "answer.final" and final.status == "ok"
    assert m.finished and m.outcome["outcome"] == "answer" and m.state == S.FINISHED
    roles = [c.role for c in m.chat]
    assert roles[0] == "task" and "agent" in roles and roles[-1] == "system"
    answer = next(c for c in m.chat if c.role == "agent")
    assert "the seed point" in answer.text and "sel:1 (target)" in answer.text
    assert m.budget.requests_used == 3 and m.budget.requests_left == 7
    assert m.trail and m.trail[0].render_id == "r:1" and m.trail[0].card_key == "o:0"
    assert m.agent_view is not None and m.agent_view["crop"] is not None  # initial crop
    assert m.scene_changes == 1 and m.membership_rev == 1
    assert all(c.title() for c in m.card_list())
    assert m.chat_lines(40)[0].startswith("TASK: ")


def test_invalid_reply_and_rejection_cards(run_dir):
    agent_episode(run_dir, fake_engine, ["this is prose, not JSON", 'select.pick {"render_id":"r:99","pixel":[1,1]}',
                                         FINAL.replace("sel:1", "sel:7")])
    m = WorkspaceModel(run_dir).apply_all(_events(run_dir))
    bad = [c for c in m.card_list() if c.key.startswith("#")]
    assert len(bad) == 1 and bad[0].status == "rejected" and bad[0].error_code == "INVALID_JSON"
    assert bad[0].badge == "E" and bad[0].observation_id is not None
    unk = m.cards["a:1"]
    assert unk.status == "rejected" and unk.error_code == "UNKNOWN_HANDLE"
    assert m.n_errors >= 2


def test_events_out_of_order_rejected():
    m = WorkspaceModel()
    m.apply({"seq": 3, "run_id": "r", "t": 0.0, "type": "run_state", "action_id": None,
             "payload": {"from": "IDLE", "to": "RUNNING"}})
    with pytest.raises(ValueError):
        m.apply({"seq": 3, "run_id": "r", "t": 0.0, "type": "run_state", "action_id": None,
                 "payload": {"from": "RUNNING", "to": "PAUSED"}})


def test_approval_card_appears_and_resolves(run_dir):
    """An edit waits for approval: the card shows it while pending, then resolves (live, via a bus subscriber)."""
    import threading

    from pcharness.agent import Agent, ImageRetention, PromptConfig, ScriptPolicy
    from pcharness.agent.backends import run_budget
    from pcharness.gui.controller import GuiConfig
    from pcharness.llm import MockLLM

    eng = fake_engine(GuiConfig(scene="x", edit=True), "agent", AskHuman(timeout_s=30), str(run_dir))
    m = WorkspaceModel(run_dir)
    seen: list[tuple] = []

    def sub(ev):
        m.apply(ev)
        if ev.type.value == "approval_requested":
            seen.append((m.pending_approval, controls_for(m.state, busy=True, pending_approval=True,
                                                          mode="agent")))
            threading.Thread(target=eng.resolve_approval, args=(ev.payload["token"], True)).start()
    eng.bus.subscribe(sub, lossless=True)
    lines = [PICK, SAVE, 'edit.delete {"handle":"sel:1"}', FINAL]
    llm = MockLLM(ScriptPolicy(lines), budget=run_budget(10, 12), max_attempts=1)
    Agent(eng, llm, PromptConfig(), ImageRetention()).run("delete it", 10)
    eng.close()
    card, ctl = seen[0]
    assert card is not None and card.kind == "points.delete" and "sel:1" in card.summary and card.tool == "edit.delete"
    assert ctl.approve and ctl.deny and ctl.cancel and not ctl.run
    assert m.pending_approval is None
    d = m.cards["a:3"]
    assert d.approval["resolved"]["approved"] is True and d.approval["resolved"]["by"] == "human"
    assert d.status == "ok" and m.scene_rev == 1
    assert any("approved by you" in c.text for c in m.chat)


def test_denied_approval_card(run_dir):
    from pcharness.runtime import AutoDeny

    agent_episode(run_dir, fake_engine, [PICK, SAVE, 'edit.delete {"handle":"sel:1"}', FINAL], edit=True,
                  policy=AutoDeny())
    m = WorkspaceModel(run_dir).apply_all(_events(run_dir))
    d = m.cards["a:3"]
    assert d.status == "error" and d.error_code == "APPROVAL_DENIED"
    assert d.approval["resolved"]["approved"] is False and m.pending_approval is None


@pytest.mark.parametrize("state,busy,approval,mode,on", [
    (None, False, False, None, {"run", "step", "send", "manual", "settings"}),
    (S.IDLE, False, False, None, {"run", "step", "send", "manual", "settings"}),
    (S.RUNNING, True, False, "agent", {"pause", "cancel", "send"}),
    (S.RUNNING, False, False, "agent", {"run", "step", "pause", "cancel", "send"}),
    (S.RUNNING, False, False, "manual", {"cancel", "send", "manual"}),
    (S.RUNNING, True, False, "manual", {"cancel", "send"}),
    (S.PAUSE_REQUESTED, True, False, "agent", {"resume", "cancel", "send"}),
    (S.PAUSED, True, False, "agent", {"resume", "cancel", "send"}),
    (S.PAUSED, False, False, "agent", {"resume", "cancel", "send", "run", "step"}),
    (S.WAITING_FOR_APPROVAL, True, True, "agent", {"approve", "deny", "cancel", "send", "pause"}),
    (S.WAITING_FOR_APPROVAL, True, False, "agent", {"cancel", "send", "pause"}),
    (S.CANCEL_REQUESTED, True, False, "agent", set()),
    (S.CANCELLED, False, False, "agent", set()),
    (S.FINISHED, False, False, "agent", set()),
    (S.FAILED, False, False, "agent", set()),
])
def test_controls_per_run_state(state, busy, approval, mode, on):
    assert set(controls_for(state, busy=busy, pending_approval=approval, mode=mode).enabled()) == on


def test_controls_without_llm_and_replay():
    assert set(controls_for(None, has_llm=False).enabled()) == {"send", "manual", "settings"}
    assert set(controls_for(S.RUNNING, replay=True).enabled()) == {"scrub"}
    assert not controls_for(S.IDLE, mode="manual").run


def test_replay_produces_identical_cards(run_dir):
    """Live (bus subscriber) vs replay (run dir) of the same MockLLM run: identical cards and chat."""
    from pcharness.agent import Agent, ImageRetention, PromptConfig, ScriptPolicy
    from pcharness.agent.backends import run_budget
    from pcharness.gui.controller import GuiConfig
    from pcharness.llm import MockLLM
    from pcharness.runtime import AutoApprove

    eng = fake_engine(GuiConfig(scene="x", edit=True), "agent", AutoApprove(), str(run_dir))
    live = WorkspaceModel(run_dir)
    eng.bus.subscribe(live.apply, lossless=True)
    lines = ["not json", PICK, SAVE, 'edit.delete {"handle":"sel:1"}', "edit.undo {}", FINAL]
    Agent(eng, MockLLM(ScriptPolicy(lines), budget=run_budget(10, 12), max_attempts=1), PromptConfig(),
          ImageRetention()).run("t", 10)
    eng.close()
    rep = ReplayModel(run_dir)
    assert rep.model.cards_snapshot() == live.cards_snapshot()
    assert [(c.role, c.text) for c in rep.model.chat] == [(c.role, c.text) for c in live.chat]
    assert [t.render_id for t in rep.model.trail] == [t.render_id for t in live.trail]
    assert rep.model.outcome == live.outcome and rep.model.scene_rev == live.scene_rev == 2


def test_replay_scrub(run_dir):
    agent_episode(run_dir, fake_engine, [PICK, SAVE, FINAL])
    rep = ReplayModel(run_dir)
    full = rep.model.cards_snapshot()
    n = len(rep.events)
    m0 = rep.scrub(0)
    assert m0.cards == {} and m0.state == S.IDLE
    pos = rep.card_positions()
    assert [k for k, _ in pos][:3] == ["o:0", "init:2", "a:1"]
    m1 = rep.scrub(pos[0][1])
    assert list(m1.cards) == ["o:0"] and m1.cards["o:0"].observation_id == "o:0"
    m2 = rep.scrub(pos[2][1])
    assert list(m2.cards) == ["o:0", "init:2", "a:1"]
    back = rep.scrub(pos[1][1])
    assert list(back.cards) == ["o:0", "init:2"]
    assert rep.scrub(n).cards_snapshot() == full


def test_agent_view_mode_banner_stale_and_restore(run_dir):
    from pcharness.runtime import AutoApprove

    agent_episode(run_dir, fake_engine, [PICK, SAVE, 'edit.delete {"handle":"sel:1"}',
                                         'view.preset {"preset":"front"}', FINAL], edit=True, policy=AutoApprove())
    m = ReplayModel(run_dir).model
    av = AgentViewMode()
    human = object()
    av.enter(human, "exact")
    t = av.target(m)
    assert t["render_id"] == m.latest_render() == "r:3" and t["image_path"].exists()
    assert t["banner"] == "AGENT VIEW r:3 (scene_rev 1)" and not t["stale"] and t["variant"] == "clean"
    av.selected = "r:1"
    av.variant = "marked"  # no marked image: falls back to clean
    t1 = av.target(m)
    assert t1["stale"] and t1["variant"] == "clean" and "scene is now at scene_rev 1" in t1["banner"]
    assert t1["banner"].startswith("AGENT VIEW r:1 (scene_rev 0)")
    av.enter(object(), "locked")  # switching sub-mode keeps the original human camera
    assert av.submode == "locked" and av.leave() is human and not av.on
    with pytest.raises(ValueError):
        av.enter(human, "bogus")


def test_wrap():
    assert wrap("a" * 10 + " " + "b" * 10, 12) == ["a" * 10, "b" * 10]
    assert wrap("x\ny") == ["x", "y"]


def test_follow_latest(run_dir):
    """The "Follow latest" toggle (replaces the "Latest" button). ON by default: the newest card and render are shown
    and follow every new step; picking an older card turns it OFF and pins that step; turning it ON jumps back."""
    agent_episode(run_dir, fake_engine, [PICK, SAVE, 'view.orbit {"d_yaw_deg":30}', 'view.preset {"preset":"front"}',
                                         FINAL])
    rep = ReplayModel(run_dir)
    n = len(rep.events)
    positions = [p for _, p in rep.card_positions()]
    m = rep.scrub(positions[2])
    av = AgentViewMode()
    assert av.follow and av.shown_card(m) == list(m.cards)[-1] and av.target(m)["render_id"] == m.latest_render()
    # new steps arrive: still following
    m = rep.scrub(n)
    assert av.shown_card(m) == list(m.cards)[-1] and av.target(m)["render_id"] == m.latest_render()
    # picking the newest card while following changes nothing
    assert av.select_step(m, list(m.cards)[-1]) and av.follow and av.selected is None
    # picking an older card with a render: follow OFF, that step pinned
    older = next(k for k, c in m.cards.items() if c.renders and c.renders[-1] != m.latest_render())
    assert not av.select_step(m, older)
    assert not av.follow and av.shown_card(m) == older and av.target(m)["render_id"] == m.cards[older].renders[-1]
    # a card without a render pins the card and keeps the render shown
    shown = av.target(m)["render_id"]
    plain = [k for k, c in m.cards.items() if not c.renders]
    if plain:
        av.select_step(m, plain[0])
        assert av.shown_card(m) == plain[0] and av.target(m)["render_id"] == shown
    # while OFF, scrubbing a replay back drops a vanished pin: fall back to the newest existing step
    m2 = rep.scrub(positions[1])
    assert av.shown_card(m2) in m2.cards and av.target(m2) is not None
    m = rep.scrub(n)
    # back ON: jumps to the newest step and follows again
    av.set_follow(True)
    assert av.follow and av.selected is None and av.card is None
    assert av.shown_card(m) == list(m.cards)[-1] and av.target(m)["render_id"] == m.latest_render()
    # unticking pins what is shown now
    av.pin_current(m)
    assert not av.follow and av.shown_card(m) == list(m.cards)[-1] and av.selected == m.latest_render()


def test_legend_rows_readable():
    from pcharness.gui.viz import legend_rows

    assert legend_rows([]) == []
    rows = legend_rows([("obj:1", "board", (255, 140, 0)), ("sel:2", "", (0, 150, 255))])
    assert rows == [("obj:1 'board'", (255, 140, 0)), ("sel:2", (0, 150, 255))]
    many = legend_rows([(f"sel:{i}", "x", (1, 2, 3)) for i in range(8)], max_rows=5)
    assert len(many) == 6 and many[-1] == ("+3 more", None) and not any("rgb" in t for t, _ in many)


def test_panel_sections_verbose_and_plain():
    """The "Verbose" toggle: exactly which panel sections each mode shows."""
    from pcharness.gui.viewmodel import PANEL_SECTIONS, panel_sections

    assert all(panel_sections(True).values()) and list(panel_sections(True)) == list(PANEL_SECTIONS)
    plain = sorted(k for k, v in panel_sections(False).items() if v)
    assert plain == sorted(["verbose_toggle", "task", "outcome", "ground_truth", "controls", "approval", "new_run",
                            "agent_view", "follow", "timeline", "card_detail", "message", "playback"])
    hidden = sorted(k for k, v in panel_sections(False).items() if not v)
    assert hidden == sorted(["task_info", "outcome_details", "run_info", "budget", "approval_raw", "settings",
                             "ask_edits", "viz_flags", "agent_view_options", "card_raw", "thumbnails", "chat",
                             "hint", "manual", "status"])


def _stepped_state(rep, av):
    m = rep.model
    t = av.target(m)
    return (m.cards_snapshot(), m.card_lines(), [e.render_id for e in m.trail], list(m.poses),
            None if t is None else t["render_id"], av.shown_card(m), m.finished)


def test_replay_steps_back_and_forward(run_dir):
    """Replay rewind: forward then back returns the identical state; scrubbing to step k equals stepping k
    times; the trail holds exactly the renders up to the step; the outcome appears only at the last step."""
    from pcharness.gui.viewmodel import replay_selections

    agent_episode(run_dir, fake_engine, [PICK, SAVE, 'view.orbit {"d_yaw_deg":30}', 'view.preset {"preset":"front"}',
                                         FINAL])
    rep = ReplayModel(run_dir)
    av = AgentViewMode()
    st = rep.steps()
    n = len(st) - 1
    assert st[0] == 0 and st[-1] == len(rep.events) and rep.step_index == n and n >= 6
    states = []
    for k in range(n + 1):                                 # stepping forward one at a time from step 0
        rep.goto_step(k)
        assert rep.step_index == k
        states.append(_stepped_state(rep, av))
        renders = [ev for ev in rep.events[:st[k]] if (ev.type.value if hasattr(ev.type, "value") else ev.type)
                   == "render"]
        assert len(rep.model.trail) == len({ev.payload["record"]["render_id"] for ev in renders})
        assert rep.model.finished == (k == n)
    for k in range(n, -1, -1):                             # and back again: identical states
        rep.goto_step(k)
        assert _stepped_state(rep, av) == states[k]
    for k in (n, 2, 5, 0, n - 1):                          # scrubbing directly equals stepping
        assert _stepped_state(rep, av) == states[rep.step_index]
        rep.goto_step(k)
        assert _stepped_state(rep, av) == states[k]
    rep.goto_step(-5)
    assert rep.step_index == 0 and rep.model.cards == {}
    rep.goto_step(10 ** 6)
    assert rep.step_index == n
    # highlights of a step: the selection exists only once select.save ran
    save_step = next(k for k in range(n + 1) if replay_selections(rep.events[:st[k]]))
    assert [h for h, _, _ in replay_selections(rep.events[:st[save_step]])] == ["sel:1"]
    assert replay_selections(rep.events[:st[save_step - 1]]) == []


def test_plain_narration_has_no_structured_data(run_dir):
    import re

    from pcharness.gui.narrate import CODE_RE, HANDLE_RE, plain_text

    agent_episode(run_dir, fake_engine, [PICK, SAVE, 'view.orbit {"d_yaw_deg":30}', 'measure.box {"handle":"sel:9"}',
                                         'not json at all', FINAL])
    m = ReplayModel(run_dir).model
    verbose = m.card_lines()
    assert any(HANDLE_RE.search(x) for x in verbose)        # the verbose lines do carry handles
    plain = m.plain_card_lines()
    assert len(plain) == len(verbose)
    for x in plain:
        assert not HANDLE_RE.search(x) and "{" not in x and "}" not in x, x
        assert not CODE_RE.search(x) and not re.search(r"#\d", x) and not re.search(r"\[[A-Z!]\]", x), x
        assert x.isascii() and x
    assert plain_text("Saved the preview prev:1 as 'board' (obj:1, 2,391 points).") == \
        "Saved the preview as 'board' (2,391 points)."
    assert plain_text("Took numbered candidate 1 (ps:1/c:220) as a preview (prev:1, 4,004 points).") == \
        "Took numbered candidate 1 as a preview (4,004 points)."
    assert plain_text("[E] #15 Could not read the agent's reply: E_PARSE {\"tool\": 1} - retry") == \
        "Could not read the agent's reply: - retry"
    assert plain_text("The agent asks to MOVE obj:1 ('board', 4,004 points) 0.50 m.") == \
        "The agent asks to MOVE 'board' (4,004 points) 0.50 m."


def test_question_text_and_agent_picks(run_dir):
    """The plain views use the run's own question when recorded; every select.pick hit (with its world xyz) is kept
    in order for the red pick markers."""
    agent_episode(run_dir, fake_engine, [PICK, SAVE, FINAL], task="Answer the question. Question: what? Answer:")
    rows = [json.loads(x) for x in (run_dir / "events.jsonl").read_text().splitlines() if x.strip()]
    for r in rows:
        if r["type"] == "run_started":
            r["payload"]["question"] = "what?"
        if r["type"] == "observation" and r["payload"].get("action_id") == "a:1":
            r["payload"]["result"]["xyz"] = [1.0, 2.0, 0.5]
    m = WorkspaceModel(run_dir).apply_all([Event.from_dict(r) for r in rows])
    assert m.question_text == "what?" and m.task_text.startswith("Answer the question")
    assert m.chat[0].role == "task" and m.chat[0].text == "what?"
    assert m.picks == [("a:1", [1.0, 2.0, 0.5])]
    plain = WorkspaceModel(run_dir).apply_all(_events(run_dir))
    assert plain.question_text is None and plain.chat[0].text.startswith("Answer the question") and plain.picks == []
