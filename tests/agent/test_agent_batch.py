"""Action batches through the agent loop, with the mock LLM only: one request carries several actions, one observation
answers them, the budget counts requests (not actions), ``answer.final`` must be alone, ``max_batch 1`` keeps today's
prompt and rejection, replay keeps working."""

from __future__ import annotations

import json

import pytest
from ag_helpers import FINAL, PICK, SAVE, TOP, events, fake_agent, observations, of_type

from pcharness.agent import Agent, ImageRetention, PromptConfig, ScriptPolicy
from pcharness.agent.backends import run_budget
from pcharness.agent.context import task_text
from pcharness.agent.loop import prompt_options
from pcharness.agent.prompt import build_system_prompt, prompt_actions
from pcharness.llm import MockLLM, ScriptedReplayLLM
from pcharness.runtime.batch import BATCH_OPTION
from pcharness.runtime.fakes import make_fake_engine
from pcharness.runtime.protocol import parse_reply

FRONT = 'view.preset {"preset":"front"}'
LEFT = 'view.preset {"preset":"left"}'


@pytest.fixture(autouse=True)
def _no_live_client(monkeypatch):
    import pcharness.llm.client as client

    def boom(*a, **k):
        raise AssertionError("LLMClient must not be constructed in agent tests")
    monkeypatch.setattr(client.LLMClient, "__init__", boom)


def test_batch_of_three_views_is_one_request_and_one_observation(run_dir):
    agent, llm = fake_agent(run_dir, [f"{TOP} ;; {FRONT} ;; {LEFT}", f"{PICK.replace('r:3', 'r:4')} ;; {SAVE}",
                                      FINAL], max_batch=4)
    out = agent.run("find the thing", max_requests=6)
    assert (out.outcome, out.requests, out.turns) == ("answer", 3, 3)
    assert out.actions == 6 and out.protocol_errors == []
    obs = observations(run_dir)
    batch = obs[2]  # o:0, o:1 (initial views), then the batch's observation
    assert [e["status"] for e in batch["batch"]] == ["ok"] * 3 and len(batch["images"]) == 3
    assert [e["status"] for e in obs[3]["batch"]] == ["ok", "ok"] and obs[3]["created"] == ["prev:1", "sel:1"]
    # the request after the batch carries one observation block with three images
    req = llm.requests[1]
    assert req[-1].text().count('"batch":[') == 1 and len(req[-1].images()) == 3
    assert sum(1 for e in events(run_dir) if e["type"] == "llm_request") == 3
    man = json.loads((run_dir / "run.json").read_text())
    assert man["metrics"]["actions"] == 6 and man["config"]["max_batch"] == 4


def test_batch_prompt_and_task_text(run_dir):
    agent, llm = fake_agent(run_dir, [TOP, FINAL.replace("sel:1", "sel:9")], max_batch=4)
    assert BATCH_OPTION in agent.prompt_options
    assert "1–4 JSON action objects" in agent.system_prompt and "exactly one JSON object" not in agent.system_prompt
    agent.run("t", max_requests=3)
    assert llm.requests[0][1].text().startswith(task_text("t", 4))
    assert "with 1-4 pch/1 actions, one per line" in task_text("t", 4)


def test_max_batch_one_prompt_is_byte_identical(run_dir):
    agent, llm = fake_agent(run_dir, [TOP, FINAL], max_batch=1)
    assert BATCH_OPTION not in agent.prompt_options
    eng = agent.engine
    assert agent.system_prompt == build_system_prompt(eng.tools, eng.track, eng.edit, prompt_options(eng))
    assert agent.system_prompt == build_system_prompt(eng.tools, eng.track, eng.edit)  # the base prompt
    agent.run("t", max_requests=3)
    assert llm.requests[0][1].text().startswith(task_text("t"))
    assert "exactly one pch/1 action" in task_text("t")


def test_max_batch_one_rejects_two_objects_as_before(run_dir):
    two = ScriptPolicy([]).reply(f"{TOP} ;; {FRONT}", [])
    agent, _ = fake_agent(run_dir, [json.dumps(two), TOP, FINAL], max_batch=1)
    out = agent.run("t", max_requests=5)
    assert [e["code"] for e in out.protocol_errors][:1] == ["MULTIPLE_ACTIONS"]


def test_final_in_batch_then_alone(run_dir):
    pick = PICK.replace("r:3", "r:1")
    agent, _ = fake_agent(run_dir, [f"{pick} ;; {SAVE} ;; {FINAL}", FINAL], max_batch=4)
    out = agent.run("t", max_requests=5)
    assert out.outcome == "answer" and out.turns == 2
    assert [e["code"] for e in out.protocol_errors] == ["FINAL_IN_BATCH"]
    b = observations(run_dir)[2]["batch"]
    assert [e["status"] for e in b] == ["ok", "ok", "not_run"] and b[2]["code"] == "FINAL_IN_BATCH"


def test_stop_at_first_error_in_the_loop(run_dir):
    bad = 'select.save {"source":"prev:9","name":"s"}'
    agent, _ = fake_agent(run_dir, [f"{TOP} ;; {bad} ;; {FRONT}", TOP, FINAL.replace("sel:1", "sel:9")],
                          max_batch=4)
    agent.run("t", max_requests=4)
    b = observations(run_dir)[2]
    assert [e["status"] for e in b["batch"]] == ["ok", "error", "not_run"]
    assert b["error"]["code"] == "UNKNOWN_HANDLE" and b["batch"][2]["reason"] == "stopped after a:2 failed"


def test_batch_too_long_counts_as_invalid_output(run_dir):
    five = " ;; ".join([TOP, FRONT, LEFT, 'view.preset {"preset":"right"}', 'view.preset {"preset":"back"}'])
    agent, _ = fake_agent(run_dir, [five, five], max_batch=4)
    out = agent.run("t", max_requests=5)
    assert [e["code"] for e in out.protocol_errors] == ["BATCH_TOO_LONG"] * 2
    assert out.outcome == "no_answer" and out.reason.startswith("REPEATED_FAILURE") and out.actions == 0


def test_human_input_mid_batch(run_dir):
    holder = {}

    def fn(messages):
        n = len([m for m in messages if m.role == "assistant"])
        if n == 0:
            holder["agent"].inject_human("look at the door")  # queued before the batch runs
            return ScriptPolicy([]).reply(f"{TOP} ;; {FRONT}", messages)
        return None
    eng = make_fake_engine(run_dir, max_batch=4)
    agent = Agent(eng, MockLLM(fn, budget=run_budget(3, 12), max_attempts=1), PromptConfig(), ImageRetention())
    holder["agent"] = agent
    agent.start("t", 3)
    agent.step()
    o = observations(run_dir)[-1]
    assert [e["status"] for e in o["batch"]] == ["ok", "not_run"]
    assert o["batch"][1]["reason"] == "stopped: human input arrived" and o["human_input"][0]["text"] == "look at the door"
    eng.finish("no_answer", "test")


def test_must_finalize_runs_only_the_batch_final(run_dir):
    """The last allowed reply's answer.final runs alone; the batch's SAVE is not run, so the final's
    grounding (sel:1) is unknown and the strict engine rejects it -> no answer (the lenient benchmark engine drops it)."""
    pick = PICK.replace("r:3", "r:1")
    agent, _ = fake_agent(run_dir, [pick, f"{SAVE} ;; {FINAL}"], max_batch=4)
    out = agent.run("t", max_requests=2)
    assert out.outcome == "no_answer"
    assert [e["code"] for e in out.protocol_errors][-1:] == ["UNKNOWN_HANDLE"]


def test_replay_of_a_batch_run(run_dir):
    script = [f"{TOP} ;; {FRONT}", f"{PICK.replace('r:3', 'r:4')} ;; {SAVE}", FINAL]
    agent, _ = fake_agent(run_dir / "a", script, max_batch=4)
    agent.run("t", max_requests=6)
    agent.engine.close()
    eng = make_fake_engine(run_dir / "b", max_batch=4)
    replay = ScriptedReplayLLM(run_dir / "a", strict=True, model="mock", image_detail=None,
                               budget=run_budget(6, 12), max_attempts=1)
    out = Agent(eng, replay, PromptConfig(), ImageRetention()).run("t", max_requests=6)
    eng.close()
    assert out.outcome == "answer"

    def norm(evs):
        res = []
        for e in evs:
            p = dict(e["payload"])
            p.pop("latency_s", None)
            if e["type"] == "llm_response":
                p.pop("model", None)
            res.append((e["seq"], e["type"], e["action_id"], p))
        return res
    assert norm(events(run_dir / "a")) == norm(events(run_dir / "b"))
    batch_events = [e for e in of_type(run_dir / "a", "action_proposed") if "batch_id" in e["payload"]]
    assert [(e["payload"]["batch_id"], e["payload"]["batch_index"]) for e in batch_events] == [
        ("b:1", 1), ("b:1", 2), ("b:2", 1), ("b:2", 2)]


def test_every_batch_prompt_example_parses_as_a_batch():
    from pcharness.tools import ToolRegistry

    p = build_system_prompt(ToolRegistry("T1", False), "T1", False, (BATCH_OPTION,))
    blocks = [b for b in p.split("```json\n")[1:]]
    batch_block = blocks[0].split("\n```")[0]
    envs = parse_reply(batch_block, 4)
    assert len(envs) == 2 and envs[0].observation_id == envs[1].observation_id
    assert all(parse_reply(a, 4) for a in prompt_actions(p))


@pytest.mark.parametrize("max_batch, want", [(1, "reply with one short JSON object"),
                                             (4, "reply with fewer, shorter JSON action objects")])
def test_truncation_note_is_batch_aware(run_dir, max_batch, want):
    """The cut-off note asks for one object only when one action per reply is allowed."""
    from pcharness.llm import MockReply

    partial = '{"protocol":"pch/1","action_id":"a:1","observation_id":"o:1","tool":"view.pre'
    agent, llm = fake_agent(run_dir, [MockReply(text=partial, status="truncated"), TOP, FINAL], max_batch=max_batch)
    agent.run("t", max_requests=5)
    assert want in llm.requests[1][-1].text()


def test_batch_prompt_states_the_duplicate_rule_and_no_image_cap():
    from pcharness.tools import ToolRegistry

    p = build_system_prompt(ToolRegistry("T1", False), "T1", False, (BATCH_OPTION,))
    assert "Never repeat an action in one reply; each runs once." in p
    assert "not_shown" not in p and "images_left" not in p          # no image caps
    base = build_system_prompt(ToolRegistry("T1", False), "T1", False)
    assert "runs once" not in base and "not_shown" not in base
