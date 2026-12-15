"""Action batches in the front ends: GUI cards and narration, the event printer, the replay HTML grouping,
``pch run --max-batch``, ``pch replay`` of old traces (no ``batch_id``) and of batch runs."""

from __future__ import annotations

import json
from pathlib import Path

from pcharness.agent import Agent, ImageRetention, PromptConfig, ScriptPolicy
from pcharness.agent.backends import run_budget
from pcharness.cli.main import main
from pcharness.cli.printer import EventPrinter
from pcharness.cli.session import resolve_max_batch
from pcharness.contracts import Event
from pcharness.gui import narrate
from pcharness.gui.controller import GuiConfig
from pcharness.gui.viewmodel import ReplayModel, WorkspaceModel
from pcharness.llm import MockLLM
from pcharness.runtime.batch import FRONT_END_MAX_BATCH
from pcharness.runtime.fakes import make_fake_engine

TOP = 'view.preset {"preset":"top"}'
FRONT = 'view.preset {"preset":"front"}'
BAD = 'select.save {"source":"prev:9","name":"s"}'
FINAL = ('answer.final {"answer":"x","grounding":[],"confidence":0.5,"limitations":"mock, nothing grounded"}')


def _events(run_dir: Path) -> list[Event]:
    return [Event.from_dict(json.loads(x)) for x in (run_dir / "events.jsonl").read_text().splitlines() if x.strip()]


def _episode(run_dir: Path, lines: list[str], max_batch: int = 4) -> Agent:
    eng = make_fake_engine(run_dir, max_batch=max_batch)
    agent = Agent(eng, MockLLM(ScriptPolicy(lines), budget=run_budget(6, 12), max_attempts=1), PromptConfig(),
                  ImageRetention())
    agent.run("find it", max_requests=6)
    eng.close()
    return agent


def test_cards_and_narration_group_a_batch(run_dir):
    _episode(run_dir, [f"{TOP} ;; {BAD} ;; {FRONT}", FINAL])
    m = WorkspaceModel(run_dir).apply_all(_events(run_dir))
    a1, a2, a3 = m.cards["a:1"], m.cards["a:2"], m.cards["a:3"]
    assert [(c.batch_id, c.batch_index, c.batch_len) for c in (a1, a2, a3)] == [("b:1", i, 3) for i in (1, 2, 3)]
    assert (a1.status, a2.status, a3.status) == ("ok", "rejected", "not_run")  # resolve-stage failure
    assert a1.observation_id == a2.observation_id == a3.observation_id == "o:2"
    assert a1.images and a1.images[0].render_id == a1.renders[0] and not a3.images
    assert a2.error_code == "UNKNOWN_HANDLE" and a3.reason == "stopped after a:2 failed"
    s1, s2, s3 = (c.sentence(m.handle_info) for c in (a1, a2, a3))
    assert s1.startswith("The model sent 3 actions in one reply: (1/3) ")
    assert s2.startswith("(2/3) Rejected (select.save)")
    assert s3 == "(3/3) Not run (view.preset): the batch stopped because a:2 failed."
    assert "The model sent 3 actions in one reply: 2 ran (1 failed), 1 not run" in [c.text for c in m.chat][-3]
    assert m.cards["a:4"].status == "ok" and m.cards["a:4"].batch_len is None  # answer.final alone
    replay = ReplayModel(run_dir)
    assert replay.model.cards_snapshot() == m.cards_snapshot()


def test_final_in_batch_narration(run_dir):
    _episode(run_dir, [f"{TOP} ;; {FINAL}", FINAL])
    m = WorkspaceModel(run_dir).apply_all(_events(run_dir))
    fin = m.cards["a:2"]
    assert fin.status == "not_run" and fin.error_code == "FINAL_IN_BATCH"
    assert "the final answer must be sent alone" in fin.sentence()
    assert m.finished and m.outcome["outcome"] == "answer"
    assert narrate.ERROR_WORDS["BATCH_TOO_LONG"] and narrate.plain_card(fin)


def test_batch_summary_words():
    s = narrate.batch_summary([{"status": "ok"}, {"status": "not_run", "reason": "duplicate of a:1 (same tool and "
                                                                                 "args): run once"}])
    assert s == "The model sent 2 actions in one reply: 1 ran, 1 not run (duplicate of a:1 (same tool and args): run once)."
    assert narrate.not_run_reason(None, "stopped: human input arrived") == "the batch stopped: human input arrived"


def test_printer_lines(run_dir):
    _episode(run_dir, [f"{TOP} ;; {BAD} ;; {FRONT}", FINAL])
    pr = EventPrinter(None, verbose=True)
    lines = [ln for ln in (pr.format(e) for e in _events(run_dir)) if ln]
    assert any(ln.startswith("[a:1] > [b:1 1/3] view.preset") for ln in lines)
    assert any(ln.startswith("[a:3] not run view.preset: stopped after a:2 failed") for ln in lines)
    obs = next(ln for ln in lines if ln.startswith("[o:2]"))
    assert "batch of 3 [a:1 view.preset ok, a:2 select.save error UNKNOWN_HANDLE, a:3 view.preset not_run]" in obs


def test_replay_html_groups_the_batch(run_dir):
    from pcharness.cli.replay import write_html
    from pcharness.runtime import RunReader

    _episode(run_dir, [f"{TOP} ;; {FRONT}", FINAL])
    page = write_html(RunReader(run_dir), run_dir / "replay.html").read_text()
    assert page.count('<div class="batch">') == 1 and "b:1: the model sent 2 actions in one reply" in page
    assert '<td class="ok">ok</td>' in page
    assert page.count("<div") == page.count("</div>")


def test_old_trace_without_batch_ids_still_replays(run_dir):
    """A max_batch 1 run (no batch keys, like every trace before 0.11) through the view-model, printer and HTML."""
    from pcharness.cli.replay import write_html
    from pcharness.runtime import RunReader

    _episode(run_dir, [TOP, FINAL], max_batch=1)
    evs = _events(run_dir)
    assert not any("batch_id" in e.payload for e in evs)
    m = WorkspaceModel(run_dir).apply_all(evs)
    assert all(c.batch_len is None for c in m.cards.values()) and m.outcome["outcome"] == "answer"
    page = write_html(RunReader(run_dir), run_dir / "replay.html").read_text()
    assert '<div class="batch">' not in page
    assert main(["replay", str(run_dir), "--quiet"]) == 0


def test_pch_run_max_batch_and_replay_inherits_it(run_dir, capsys):
    script = run_dir / "mock.txt"
    script.write_text(f"{TOP} ;; {FRONT}\n{FINAL}\n", encoding="utf-8")
    run = run_dir / "run"
    assert main(["run", "--scene", "fake", "--llm", f"mock:{script}", "--run-dir", str(run), "--no-sheet"]) == 0
    cfg = json.loads((run / "run.json").read_text())
    assert cfg["config"]["max_batch"] == FRONT_END_MAX_BATCH and cfg["metrics"]["actions"] == 3
    err = capsys.readouterr().err
    assert "up to 4 action(s) per reply" in err and "actions=3" in err
    # replay:RUN_DIR takes the recorded max_batch; an explicit --max-batch wins
    assert resolve_max_batch(None, f"replay:{run}") == 4 and resolve_max_batch(2, f"replay:{run}") == 2
    rep = run_dir / "rep"
    assert main(["run", "--scene", "fake", "--llm", f"replay:{run}", "--run-dir", str(rep), "--no-sheet"]) == 0
    assert json.loads((rep / "run.json").read_text())["config"]["max_batch"] == 4
    one = run_dir / "one"
    assert main(["run", "--scene", "fake", "--llm", f"mock:{script}", "--run-dir", str(one), "--no-sheet",
                 "--max-batch", "1"]) == 0  # the two-object reply is MULTIPLE_ACTIONS, then the final answers
    assert json.loads((one / "run.json").read_text())["config"]["max_batch"] == 1
    errs = [e.payload["error"]["code"] for e in _events(one) if e.type.value == "observation" and e.payload["error"]]
    assert errs == ["MULTIPLE_ACTIONS"]
    assert main(["run", "--scene", "fake", "--llm", f"mock:{script}", "--run-dir", str(run_dir / "bad"),
                 "--max-batch", "0"]) == 1


def test_replay_of_a_run_without_max_batch_uses_one(run_dir):
    (run_dir / "old").mkdir(parents=True)
    (run_dir / "old" / "run.json").write_text(json.dumps({"config": {"first_view": "default"}}))
    assert resolve_max_batch(None, f"replay:{run_dir / 'old'}") == 1
    assert resolve_max_batch(None, "mock:x.txt") == FRONT_END_MAX_BATCH


def test_gui_config_default_and_engine_factory(run_dir):
    from pcharness.gui.controller import default_engine_factory

    cfg = GuiConfig(scene="fake")
    assert cfg.max_batch == FRONT_END_MAX_BATCH
    eng = default_engine_factory(cfg, "agent", None, str(run_dir / "agent"))
    assert eng.max_batch == FRONT_END_MAX_BATCH
    eng.close()
    eng = default_engine_factory(cfg, "manual", None, str(run_dir / "manual"))
    assert eng.max_batch == 1
    eng.close()
