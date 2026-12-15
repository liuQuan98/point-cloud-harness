"""Plain-English timeline sentences (real MockLLM episode on the real stack, every registered tool
spec, errors and warnings), the approval card text, chat wording, "Ask me before edits" auto-approval."""

from __future__ import annotations

import json

import pytest
from gui_helpers import agent_episode, controller, real_engine, wait_for

from pcharness.gui import narrate
from pcharness.gui.viewmodel import ApprovalCard, ReplayModel, StepCard, WorkspaceModel

LINES = [
    'view.orbit {"d_yaw_deg":180,"zoom":1.3}',
    'view.preset {"preset":"top","projection":"ortho"}',
    'candidate.propose {"scale":"coarse"}',
    'candidate.inspect {"render_id":"r:5","marks":[1,2]}',
    'candidate.children {"handle":"ps:1/c:1"}',
    'select.from_candidates {"render_id":"r:5","marks":[1]}',
    'select.save {"source":"prev:1","name":"board","label":"board"}',
    'select.pick {"render_id":"r:5","pixel":[320,239],"radius_px":8}',
    'select.save {"source":"prev:2","name":"seed"}',
    'select.grow {"seeds":["sel:1"],"max_radius_m":0.5}',
    'select.combine {"op":"union","a":"obj:1","b":"sel:1"}',
    'measure.distance {"a":"obj:1","b":"sel:1","definition":"centroid"}',
    'measure.box {"handle":"obj:1"}',
    'measure.height {"handle":"obj:1"}',
    'relation.query {"a":"obj:1","b":"sel:1","predicate":"above","frame":"world"}',
    'select.show {"handles":["obj:1"]}',
    'view.crop {"clear":true}',
    'view.set {"eye":[-2,-3,2.5],"target":[0.5,0.5,0.4],"fov_v_deg":45}',
    'edit.transform {"handle":"obj:1","translate":[0.5,0,0]}',
    'edit.delete {"handle":"sel:1"}',
    'edit.undo {}',
    'measure.box {"handle":"sel:99"}',
    'answer.final {"answer":"the board","grounding":[{"handle":"obj:1","role":"target"}],"confidence":0.7,'
    '"limitations":"mock"}',
]


@pytest.fixture(scope="module")
def episode_model():
    from pathlib import Path

    from gui_helpers import REPO

    rd = REPO / "outputs" / "pytest" / "gui_narrate_episode"
    if rd.exists():
        import shutil

        shutil.rmtree(rd)
    rd.mkdir(parents=True)
    agent_episode(Path(rd), real_engine("table_chairs"), LINES, edit=True, max_requests=40)
    return ReplayModel(rd).model


def test_every_card_of_a_real_episode_has_a_plain_sentence(episode_model):
    m = episode_model
    sentences = {c.key: c.sentence(m.handle_info, m.finished and m.is_last_card(c.key)) for c in m.card_list()}
    for key, s in sentences.items():
        assert s and "{" not in s and not s.startswith("Ran "), (key, s)
    tools = {c.tool for c in m.card_list()}
    assert len(tools & set(narrate.TEMPLATES)) >= 21
    s = sentences
    assert s["o:0"].startswith("Started: gave the agent the task")
    assert s["init:2"] == "Initial view: looked at the room from an oblique angle."
    assert s["a:1"] == "Rotated the view 180° counter-clockwise (seen from above) and zoomed in 1.3×."
    assert s["a:2"] == "Looked at the room from the top (plan view)."
    assert s["a:3"].startswith("Split the scene into 240 candidate parts (coarse); 5 are numbered")
    assert s["a:4"].startswith("Inspected candidate 1: about 1.60 × 0.90 × 0.73 m, 72% visible; candidate 2:")
    assert s["a:5"].startswith("Candidate ps:1/c:1 splits into 6 finer parts")
    assert s["a:6"] == "Took numbered candidate 1 (ps:1/c:1) as a preview (prev:1, 2,391 points)."
    assert s["a:7"] == "Saved the preview prev:1 as 'board' (obj:1, 2,391 points)."
    assert s["a:8"].startswith("Picked point ") and "pixel (320, 239) of image r:5" in s["a:8"]
    assert s["a:10"].startswith("Grew sel:1 ('seed') into nearby similar points (up to 0.5 m): prev:3, 10 points.")
    assert "Note: part of it is hidden in this view." in s["a:10"]
    assert s["a:11"].startswith("Joined obj:1 ('board') and sel:1 ('seed')")
    assert s["a:12"] == "Measured the distance between obj:1 ('board') and sel:1 ('seed'): 0.61 m (centroids)."
    assert s["a:13"].startswith("Measured obj:1 ('board'): 1.60 × 0.90 × 0.73 m, centre at (2.50, 2.00, 0.61)")
    assert s["a:14"] == ("Measured the height of obj:1 ('board'): from 0.02 m to 0.75 m above the floor "
                         "(0.73 m tall).")
    assert s["a:15"] == "Checked whether obj:1 ('board') is above sel:1 ('seed'): yes (margin 0.61 m)."
    assert s["a:16"] == "Highlighted obj:1 ('board'), 72% visible in the view."
    assert s["a:17"] == "Removed the crop: the whole scene is visible again."
    assert s["a:18"].startswith("Moved the camera to (-2.00, -3.00, 2.50), looking at (0.50, 0.50, 0.40)")
    assert s["a:19"] == ("Moved obj:1 ('board') 0.50 m along +x (world frame) (2,391 points) (auto-approved).")
    assert s["a:20"] == "Deleted sel:1 ('seed'): 1 point hidden from the scene (undoable) (auto-approved)."
    assert s["a:21"].startswith("Undid the delete (scene revision 3)")
    assert s["a:22"] == "Rejected (measure.box): it used a handle that does not exist (sel:99) — the agent will retry."
    assert s["a:23"] == "Gave the final answer: “the board” (confidence 70%), pointing at obj:1 ('board') as the target."
    # chat wording: approvals and the outcome in plain English
    texts = [c.text for c in m.chat if c.role == "system"]
    assert any("auto-approved" in t for t in texts) and texts[-1] == "Run finished: the agent gave its final answer."
    assert all("[E]" not in line for line in m.card_lines() if "Rejected" not in line)


def test_every_registered_tool_has_a_template():
    from pcharness.tools import ToolRegistry

    names = set(ToolRegistry.default("T1", True).all_specs())
    assert names <= set(narrate.TEMPLATES), names - set(narrate.TEMPLATES)
    for name in sorted(names):
        for status, args, result in (("ok", {}, {}), ("running", {}, None), ("empty", {"handle": "sel:1"}, {})):
            c = StepCard(key="a:1", actor="agent", tool=name, args=args, status=status, result=result)
            s = narrate.describe_card(c)
            assert s and "{" not in s and not s.startswith("Ran "), (name, status, s)
            if status == "running":
                assert s.endswith("(running...)")


def test_errors_warnings_and_fallback():
    c = StepCard(key="#7", status="rejected", error_code="INVALID_JSON", error_message="Expecting value")
    assert narrate.describe_card(c) == "Could not read the agent's reply: the reply was not valid JSON — the agent will retry."
    c = StepCard(key="a:2", tool="measure.distance", status="rejected", error_code="INVALID_ARGS",
                 error_message="measure.distance: args: 'definition' is a required property")
    assert narrate.describe_card(c) == ("Rejected (measure.distance): the arguments were invalid ('definition' is a "
                                        "required property) — the agent will retry.")
    c = StepCard(key="a:3", tool="candidate.inspect", status="error", error_code="STALE_PROPOSAL")
    assert "out of date" in narrate.describe_card(c, run_over=True) and narrate.describe_card(c, run_over=True)\
        .endswith("the run ended.")
    c = StepCard(key="a:4", tool="answer.final", status="rejected", error_code="BUDGET_EXHAUSTED")
    assert narrate.describe_card(c) == "Not executed (answer.final): the request budget is used up."
    c = StepCard(key="a:5", tool="edit.delete", args={"handle": "obj:1"}, status="error",
                 error_code="APPROVAL_DENIED")
    assert narrate.describe_card(c, {"obj:1": {"label": "chair"}}) == \
        "Wanted to DELETE obj:1 ('chair') — you denied it; nothing changed."
    c = StepCard(key="a:6", tool="view.preset", args={"preset": "front"}, status="ok",
                 warnings=["CROP_ACTIVE", "LOW_BUDGET", "FINALIZATION_RESERVE"])
    s = narrate.describe_card(c)
    assert s.startswith("Looked at the room from the front.") and "few requests are left" in s \
        and "must answer next" in s and "cropped" not in s
    c = StepCard(key="a:7", tool="frobnicate.now", status="ok", created=["sel:3"])
    assert narrate.describe_card(c) == "Ran frobnicate.now (ok, created sel:3)."
    c = StepCard(key="a:8", tool="select.pick", args={"render_id": "r:2", "pixel": [5, 6]}, status="empty")
    assert narrate.describe_card(c) == "Clicked pixel (5, 6) of image r:2 but hit no point."
    for code in narrate.ERROR_WORDS:
        assert narrate.error_reason(code)
    from pcharness.contracts import BUS_WARNING_CODES, WarningCode

    for code in [w.value for w in WarningCode] + list(BUS_WARNING_CODES):
        assert narrate.warning_text(code) != code, code


def test_select_region_sentences_verbose_and_plain():
    """``select.region``: box / outline, snap none, snap candidates (whole parts, hidden count), fallback,
    empty, running; the plain variant drops handles but keeps the meaning."""
    def card(status, args, result, created=(), warnings=()):
        return StepCard(key="a:1", actor="agent", tool="select.region", args=args, status=status, result=result,
                        created=list(created), warnings=list(warnings))

    c = card("ok", {"render_id": "r:5", "box": [137, 274, 212, 348]}, {"n_active": 429}, ["prev:3"])
    assert narrate.describe_card(c) == ("Drew a 76×75-pixel box on image r:5 and selected the 429 points visible "
                                        "inside it (prev:3).")
    assert narrate.plain_card(c) == ("Drew a 76x75-pixel box on the image and selected the 429 points visible "
                                     "inside it.")
    c = card("ok", {"render_id": "r:5", "polygon": [[1, 2], [30, 4], [25, 60], [7, 50], [2, 30]],
                    "snap": "candidates"},
             {"n_active": 1512, "fallback": False, "candidate_ids": [5, 6, 7], "n_not_visible_in_last_render": 916},
             ["prev:4"], ["PARTIAL_VISIBILITY"])
    assert narrate.describe_card(c) == (
        "Drew a 5-corner outline on image r:5 and took the 3 candidate parts mostly inside it, whole: 1,512 points "
        "(prev:4), 916 of them hidden in that view. Note: part of it is hidden in this view.")
    assert narrate.plain_card(c) == (
        "Drew a 5-corner outline on the image and took the 3 candidate parts mostly inside it, whole: 1,512 points, "
        "916 of them hidden in that view. Note: part of it is hidden in this view.")
    c = card("ok", {"render_id": "r:2", "box": [1, 2, 40, 50], "snap": "candidates"},
             {"n_active": 1, "fallback": False, "candidates": ["ps:2/c:7"], "n_not_visible_in_last_render": 0},
             ["prev:6"])
    assert narrate.describe_card(c) == ("Drew a 40×49-pixel box on image r:2 and took the one candidate part mostly "
                                        "inside it, whole: 1 point (prev:6).")
    c = card("ok", {"render_id": "r:2", "box": [1, 2, 40, 50], "snap": "candidates"},
             {"n_active": 12, "fallback": True}, ["prev:5"])
    assert narrate.describe_card(c) == ("Drew a 40×49-pixel box on image r:2; no candidate part was mostly inside "
                                        "it, so it selected the 12 points visible inside it (prev:5).")
    assert "prev" not in narrate.plain_card(c) and "r:2" not in narrate.plain_card(c)
    c = card("empty", {"render_id": "r:2", "box": [0, 0, 3, 3]}, {"n_visible_px": 0})
    assert narrate.describe_card(c) == "Drew a 4×4-pixel box on image r:2 but it covered no visible point."
    assert narrate.plain_card(c) == "Drew a 4x4-pixel box on the image but it covered no visible point."
    c = card("running", {"render_id": "r:2", "polygon": [[0, 0], [9, 0], [0, 9]]}, None)
    assert narrate.describe_card(c) == "Drew a 3-corner outline on image r:2 to select what is inside it (running...)"
    c = card("ok", {"render_id": "r:2", "box": "junk"}, {"n_active": 3}, ["prev:1"])   # malformed args never break
    assert narrate.describe_card(c).startswith("Drew a box on image r:2")


def test_global_warnings_and_human_messages_in_chat():
    m = WorkspaceModel()
    ev = lambda seq, t, p, aid=None: {"seq": seq, "run_id": "r", "t": 0.0, "type": t, "action_id": aid, "payload": p}
    m.apply(ev(0, "run_started", {"run_id": "r", "task": "count the chairs"}))
    m.apply(ev(1, "observation", {"observation_id": "o:0", "status": "ok"}))
    m.apply(ev(2, "warning", {"code": "LATE_RESPONSE_DISCARDED"}))
    m.apply(ev(3, "human_input", {"text": "look left"}))
    m.apply(ev(4, "run_finished", {"outcome": "no_answer", "reason": "request budget exhausted"}))
    texts = [(c.role, c.text) for c in m.chat]
    assert ("system", "Note: a late model reply was discarded.") in texts and ("human", "look left") in texts
    assert texts[-1] == ("system", "Run ended without an answer (request budget exhausted).")
    assert m.task_text == "count the chairs"


def test_approval_card_plain_language():
    info = {"obj:1": {"name": "board", "label": "board", "n_active": 4004}}
    move = ApprovalCard("apr:1", "points.transform", "transform obj:1 ...",
                        {"handle": "obj:1", "translate": [0.5, 0, 0], "rotate_z_deg": 0.0, "frame": "world"},
                        "edit.transform", "a:5")
    lines = move.lines(info)
    assert lines[0] == "The agent asks to MOVE obj:1 ('board', 4,004 points) 0.50 m along +x (world frame)."
    assert lines[-1] == narrate.EDIT_SAFETY and "dataset files are never changed" in lines[-1] and "Undo" in lines[-1]
    assert '"translate"' in move.raw()  # raw payload only behind the details expander
    rot = ApprovalCard("apr:2", "points.transform", "", {"handle": "obj:1", "translate": [0.3, -0.4, 0],
                                                        "rotate_z_deg": 90, "pivot": [1, 2, 0.5],
                                                        "frame": "camera:r:3"}, "edit.transform", "a:6")
    l2 = rot.lines(info)
    assert l2[0].startswith("The agent asks to ROTATE obj:1 ('board', 4,004 points) by 90° counter-clockwise about "
                            "the vertical axis, then MOVE it 0.50 m (+0.30 x, -0.40 y) (in the camera frame of r:3)")
    assert "(1.00, 2.00, 0.50)" in l2[1]
    dele = ApprovalCard("apr:3", "points.delete", "", {"handle": "sel:2"}, "edit.delete", "a:7")
    l3 = dele.lines({"sel:2": {"name": "seed", "n_active": 12}})
    assert l3[0] == "The agent asks to DELETE sel:2 ('seed', 12 points)." and "hidden" in l3[1]
    assert l3[-1] == narrate.EDIT_SAFETY
    # waiting card sentence
    c = StepCard(key="a:5", tool="edit.transform", args=move.payload, status="awaiting_approval")
    assert narrate.describe_card(c, info) == ("Asked to MOVE obj:1 ('board') 0.50 m along +x (world frame) — "
                                              "waiting for your approval.")


def test_ask_before_edits_off_auto_approves(run_dir):
    """The checkbox off: the edit runs without waiting, the card and chat say auto-approved; on: it waits."""
    from gui_helpers import FINAL, PICK, SAVE

    lines = [PICK, SAVE, 'edit.delete {"handle":"sel:1"}', FINAL]
    ctl, q = controller(run_dir, lines, edit=True)
    assert ctl.approval_policy.ask_first
    ctl.set_ask_before_edits(False)
    ctl.run()
    assert wait_for(lambda: ctl.model.finished and not ctl.busy, q)
    m = ctl.model
    d = m.cards["a:3"]
    assert d.status == "ok" and d.approval["resolved"]["by"] == "GuiAutoApprove"
    assert "(auto-approved)" in d.sentence(m.handle_info)
    assert any("auto-approved" in c.text for c in m.chat)
    man = json.loads((run_dir / "run.json").read_text())
    assert "GuiAutoApprove" in json.dumps(man)
    ctl.close()


def test_ascii_sanitizer():
    """Open3D's GUI font draws '?' for most non-ASCII characters; everything shown goes through ascii_text."""
    from pcharness.gui.viewmodel import ascii_text, fit_line

    assert ascii_text("a — b – c ‘q’ “dq” wait… 1.6 × 0.9 m, 45° → obj") == \
        "a - b - c 'q' \"dq\" wait... 1.6 x 0.9 m, 45 deg -> obj"
    assert ascii_text("café naïve Ångström") == "cafe naive Angstrom"
    assert ascii_text("\u00b12 \u2264 3 \u2265 1 \u00b5m\u00a0x\u200by") == "+/-2 <= 3 >= 1 um xy"
    assert ascii_text("多 \U0001f642 end") == "? ? end" and ascii_text("line1\nline2\tx") == "line1\nline2    x"
    assert ascii_text(42) == "42" and ascii_text("plain ascii") == "plain ascii"
    # timeline lines: one line, cut with ... at the width-based limit
    assert fit_line("short", 20) == "short"
    cut = fit_line("[E] #15 Could not read the agent's reply: it was outside the JSON action — the agent", 40)
    assert len(cut) <= 40 and cut.endswith("...") and cut.isascii()
    assert fit_line("first\nsecond", 40) == "first" and fit_line("", 10) == ""


def test_narrate_outcome_and_approval_text_is_ascii_after_sanitizer(episode_model):
    from pcharness.gui.outcome import build_outcome
    from pcharness.gui.viewmodel import ascii_text, wrap

    m = episode_model
    raw = [c.sentence(m.handle_info, m.finished and m.is_last_card(c.key)) for c in m.card_list()]
    raw += m.card_lines() + m.chat_lines(58)
    assert any(not x.isascii() for x in raw)                  # the templates do use typographic characters...
    assert all(ascii_text(x).isascii() for x in raw)          # ...which never reach an Open3D widget as such
    box = [x for x in raw if " × " in x][0]                   # "1.60 × 0.90 × 0.73 m"
    assert ascii_text(box).count(" x ") >= 2
    final = [x for x in raw if x.startswith("Gave the final answer")][0]
    assert ascii_text(final).startswith('Gave the final answer: "the board"')
    ov = build_outcome(m, "find")
    texts = [ov.banner, ov.headline, ov.detail, *ov.lines()]
    assert all(ascii_text(t).isascii() for t in texts)
    assert all(line.isascii() for t in texts for line in wrap(t, 40))   # wrap() sanitises too
    info = {"obj:1": {"name": "board “B”", "n_active": 4004}}
    rot = ApprovalCard("apr:2", "points.transform", "", {"handle": "obj:1", "translate": [0.3, -0.4, 0],
                                                        "rotate_z_deg": 90, "frame": "world"}, "edit.transform", "a:6")
    lines = rot.lines(info)
    assert any(not x.isascii() for x in lines) and all(y.isascii() for x in lines for y in wrap(x, 62))
    assert "by 90 deg counter-clockwise" in " ".join(wrap(lines[0], 200))
