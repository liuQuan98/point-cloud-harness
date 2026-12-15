"""The shipped samples (``samples/``): the synthetic sample runs and replays offline, ScanNet samples fail clearly
without ScanNet (and play back with ``--no-scene``), the sample files are self-consistent, and the GIF maker turns
a run into a small GIF without OpenGL. No test makes an LLM call.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from pcharness.cli.main import main
from pcharness.cli.samples import expected_verdict, scene_problem

REPO = Path(__file__).resolve().parents[2]
SAMPLES = REPO / "samples"
SYNTH = SAMPLES / "synthetic_boxes"
SYNTH_TASK = "Which box is the tallest? Ground it in your answer."
SCANNET_SAMPLES = sorted(p.parent for p in SAMPLES.glob("*/sample.json") if (p.parent / "events.jsonl").is_file())
ASSETS = REPO / "docs" / "assets"


@pytest.fixture(autouse=True)
def _no_live_llm(monkeypatch):
    import pcharness.llm.client as client

    def boom(*a, **k):
        raise AssertionError("LLMClient must not be constructed in sample tests")
    monkeypatch.setattr(client.LLMClient, "__init__", boom)


@pytest.fixture
def no_scannet(run_dir, monkeypatch):
    """Data configuration of a machine without ScanNet: the template only (placeholder roots under data/)."""
    empty = run_dir / "data.local.yaml"
    empty.write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("PCH_DATA_LOCAL", str(empty))
    monkeypatch.delenv("PCH_DATA_PROFILE", raising=False)
    return empty


def _events(run: Path) -> list[dict]:
    return [json.loads(x) for x in (run / "events.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


def _tools(run: Path) -> list[str]:
    return [e["payload"]["tool"] for e in _events(run) if e["type"] == "action_started"]


# ---------------------------------------------------------------------------------------------- synthetic sample
def test_synthetic_sample_runs_offline_and_matches_the_recording(run_dir, capsys):
    out = run_dir / "run"
    code = main(["run", "--scene", "synthetic:boxes3", "--llm", f"mock:{SYNTH / 'mock.txt'}", "--task", SYNTH_TASK,
                 "--run-dir", str(out), "--no-sheet"])
    assert code == 0
    rec = SYNTH / "run"
    assert _tools(out) == _tools(rec) == ["candidate.propose", "candidate.inspect", "measure.height",
                                          "view.preset", "answer.final"]
    new_ans = json.loads((out / "artifacts" / "answer.json").read_text(encoding="utf-8"))
    old_ans = json.loads((rec / "artifacts" / "answer.json").read_text(encoding="utf-8"))
    assert new_ans["answer"] == old_ans["answer"] == "The green box (0.8 m tall)."
    a = np.load(out / new_ans["grounding"][0]["point_ids"])
    b = np.load(rec / old_ans["grounding"][0]["point_ids"])
    assert np.array_equal(np.sort(a), np.sort(b))
    green = np.arange(4500, 6000)                       # the fixture's green box
    assert len(np.intersect1d(a, green)) / len(np.union1d(a, green)) > 0.95


def test_synthetic_recorded_run_replays_with_its_reference(run_dir, capsys):
    page = run_dir / "replay.html"
    assert main(["replay", str(SYNTH / "run"), "--html", str(page)]) == 0
    io = capsys.readouterr()
    assert "answer.final" in io.out
    assert "reference: Correct" in io.err
    html = page.read_text(encoding="utf-8")
    assert "Verdict:" in html and "point IoU 0.98" in html
    assert scene_problem(SYNTH / "run") is None
    assert expected_verdict(SYNTH / "run")[1] is True


def test_synthetic_sample_files():
    man = json.loads((SYNTH / "run" / "run.json").read_text(encoding="utf-8"))
    assert man["scene"]["scene_id"] == "synthetic:boxes3"
    assert man["config"]["llm"] == "mock:samples/synthetic_boxes/mock.txt"   # relative: no machine paths
    sample = json.loads((SYNTH / "sample.json").read_text(encoding="utf-8"))
    assert "synthetic:boxes3" in sample["commands"]["run"]


# ---------------------------------------------------------------------------------------------- ScanNet samples
def test_there_are_scannet_samples():
    assert len(SCANNET_SAMPLES) >= 5
    benches = {json.loads((s / "sample.json").read_text(encoding="utf-8"))["benchmark"] for s in SCANNET_SAMPLES}
    assert {"scanrefer", "multi3drefer", "sqa3d", "pope"} <= benches


@pytest.mark.parametrize("sample", SCANNET_SAMPLES, ids=lambda p: p.name)
def test_replay_without_scannet_names_the_scan_and_the_docs(sample, no_scannet, capsys):
    scan = json.loads((sample / "sample.json").read_text(encoding="utf-8"))["scene"]["scan"]
    assert main(["replay", str(sample), "--quiet"]) == 1
    err = capsys.readouterr().err
    assert scan in err and "docs/DATA.md" in err and "ScanNet" in err and "--no-scene" in err
    assert main(["gui", "--replay", str(sample)]) == 1     # fails before it needs a display
    err = capsys.readouterr().err
    assert scan in err and "docs/DATA.md" in err


def test_replay_without_scannet_no_scene_plays_the_log(no_scannet, run_dir, capsys):
    sample = SAMPLES / "scanrefer_black_chair"
    page = run_dir / "replay.html"
    assert main(["replay", str(sample), "--no-scene", "--html", str(page)]) == 0
    io = capsys.readouterr()
    assert "answer.final" in io.out and "reference:" in io.err
    assert "Verdict:" in page.read_text(encoding="utf-8")


def test_replay_with_scannet_checks_the_geometry(capsys):
    sample = SAMPLES / "scanrefer_black_chair"
    if scene_problem(sample) is not None:
        pytest.skip("ScanNet scan of the sample not configured on this machine")
    assert main(["replay", str(sample), "--quiet"]) == 0
    assert "geometry matches the recording" in capsys.readouterr().err


@pytest.mark.parametrize("sample", SCANNET_SAMPLES, ids=lambda p: p.name)
def test_sample_files_are_consistent(sample):
    from pcharness.data.scannet import scan_of_neutral

    man = json.loads((sample / "run.json").read_text(encoding="utf-8"))
    meta = json.loads((sample / "sample.json").read_text(encoding="utf-8"))
    task = json.loads((sample / "task.json").read_text(encoding="utf-8"))
    exp = json.loads((sample / "expected.json").read_text(encoding="utf-8"))
    adapter, _, nid = man["scene"]["scene_id"].partition(":")
    assert adapter == "scannet_neutral" and scan_of_neutral(nid) == meta["scene"]["scan"]
    assert task["scene_ref"] == {"adapter": "scannet_neutral", "scene_id": nid, "load_opts": {}}
    assert task["prompt"] == man["config"]["task"] and task["task_id"] == man["config"]["task_id"]
    # agent-side files carry no reference answer or item identity
    assert not {"bench", "item_id", "answers", "object_ids"} & set(task)
    assert "verdict" in exp and exp["item_id"] == meta["item_id"]
    # the model name is recorded once, in run.json
    assert man["model"] == "gpt-6-astra"
    events = _events(sample)
    assert all("model" not in e["payload"] for e in events if e["type"] == "llm_response")
    assert {e["run_id"] for e in events} == {man["run_id"]}
    # only the images the model saw are shipped, and every one of them is there
    files = {p.relative_to(sample).as_posix() for p in sample.rglob("*") if p.is_file()}
    renders = {e["payload"]["record"]["render_id"]: e["payload"]["record"]["variants"]
               for e in events if e["type"] == "render"}
    seen = {renders[im["render_id"]][im["variant"]] for e in events if e["type"] == "observation"
            for im in e["payload"].get("images") or []}
    assert seen and seen <= files
    assert {f for f in files if f.startswith("renders/")} == seen
    assert not [f for f in files if f.endswith(".npz") and f.startswith("renders/")]
    for e in events:
        if e["type"] == "artifact":
            assert e["payload"]["path"] in files


def test_samples_and_gifs_stay_small():
    total = sum(p.stat().st_size for p in SAMPLES.rglob("*") if p.is_file())
    assert total <= 30e6
    gifs = sorted(ASSETS.glob("*.gif"))
    assert len(gifs) >= 2
    assert sum(g.stat().st_size for g in gifs) <= 15e6
    for g in gifs:
        assert g.stat().st_size <= 3e6
        with Image.open(g) as im:
            assert im.size == (1280, 800) and getattr(im, "n_frames", 1) > 1
            assert "comment" not in im.info
    for p in SAMPLES.rglob("*.png"):
        with Image.open(p) as im:
            assert not {k for k in im.info if k not in ("dpi", "gamma", "transparency")}, p


# ---------------------------------------------------------------------------------------------- GIF maker
def _make_gif():
    """``scripts/make_gif.py`` as a module (registered so its dataclasses resolve)."""
    import sys

    if "make_gif" not in sys.modules:
        spec = importlib.util.spec_from_file_location("make_gif", REPO / "scripts" / "make_gif.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["make_gif"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["make_gif"]


def test_make_gif_on_the_synthetic_run(run_dir):
    mod = _make_gif()
    out = run_dir / "episode.gif"
    assert mod.main([str(SYNTH / "run"), "--out", str(out), "--backend", "cpu", "--tween", "1",
                     "--width", "640"]) == 0
    with Image.open(out) as im:
        assert im.width == 640 and im.n_frames >= 6
    assert out.stat().st_size < 2e6


def test_make_gif_without_scannet_fails_clearly(no_scannet, run_dir, capsys):
    mod = _make_gif()
    assert mod.main([str(SAMPLES / "pope_no_trash_can"), "--out", str(run_dir / "x.gif"), "--backend", "cpu"]) == 1
    assert "docs/DATA.md" in capsys.readouterr().err
    assert not (run_dir / "x.gif").exists()


# The dashboard panels and the text helpers, without a scene (no EGL, no data).
def test_make_gif_family_and_brief():
    mg = _make_gif()
    assert mg.family("view.preset") == "view"
    assert mg.family("relation.query") == "measure"
    assert mg.family("answer.final") == "answer"
    assert mg.family(None) == "start"
    assert mg.brief_value({"min": [0.951, -2, 0], "max": [2.2, 3.5, 2.5]}) == "[0.95,-2,0]→[2.2,3.5,2.5]"
    assert mg.brief_value(["ps:1/c:19", "ps:1/c:22"]) == "[c:19 c:22]"
    assert mg._split_top('a=[1,2], b="x, y", c={k=1, j=2}') == ["a=[1,2]", 'b="x, y"', "c={k=1, j=2}"]


def _dashboard_episode(tmp: Path):
    mg = _make_gif()
    ops = [mg.Op("o:0", "initial view", "start", "ok", "observe(first_view)", "overview 4 views", "o:0",
                 "Started: gave the agent the task."),
           mg.Op("a:1", "view.preset", "view", "ok", "view.preset(preset=\"left\")", "preset \"left\"", "r:2",
                 "Looked from the left.", memo="the chair is near the desk", batch="1/2", batch_id="b:1",
                 llm_s=12.5, llm_calls=1, tokens=5000),
           mg.Op("a:2", "candidate.inspect", "candidate", "error", "candidate.inspect(handles=[c:1])", "inspect",
                 "✗ invalid args", "Inspect failed.", batch="2/2", batch_id="b:1"),
           mg.Op("a:3", "answer.final", "answer", "ok", "answer.final(answer=\"chair\")", "final \"chair\"",
                 "\"chair\"", "Gave the final answer.")]
    steps = [mg.Step(0, None, None), mg.Step(1, None, None), mg.Step(2, None, None), mg.Step(3, None, None, final=True)]
    return mg.Episode(ops, steps, "Where is the chair?", {"answer": "chair"}, None, None, "gpt-6-astra", "medium", tmp)


def test_make_gif_panels_draw(tmp_path):
    mg = _make_gif()
    ep = _dashboard_episode(tmp_path)
    L = mg.layout()
    for k in range(len(ep.ops)):
        fr = mg.chrome(L)
        d = ImageDraw.Draw(fr)
        mg.draw_scene_header(d, L, ep)
        mg.draw_right(fr, d, L, ep, k, Image.new("RGB", (100, 80), (200, 200, 200)), "r:2 · marked", 0.5, True)
        mg.draw_progress(d, L, ep, k)
        mg.draw_call(d, L, ep, k)
        assert fr.size == (mg.W, mg.H)
    mg.draw_answer_card(fr, L, ep, "chair")
    out = tmp_path / "x.gif"
    assert mg.save_gif([fr, fr], [100, 100], out) > 0


def test_make_gif_task_never_cut():
    mg = _make_gif()
    q = " ".join(f"word{i}" for i in range(220))       # far longer than any benchmark question
    lw = mg.W - 2 * mg.M - mg.G - mg.RIGHT_W
    f, lh, lines = mg.task_text(q, lw - 30)
    assert " ".join(lines) == q                          # every word kept, no ellipsis
    assert mg.layout(mg.header_height(q)).scene_img[1] >= mg.M + 32 + lh * len(lines)
    assert len(mg.task_text("Where is the chair?", lw - 30)[2]) == 1


def test_make_gif_clock_counts_an_outage_wait_once(tmp_path):
    """``latency_s`` is the whole call, waits included, so ``wait_s`` must not be added to the API time."""
    run = tmp_path / "run"
    shutil.copytree(SYNTH / "run", run)
    events = [json.loads(ln) for ln in (run / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    first = next(i for i, e in enumerate(events) if e["type"] == "llm_response")
    events[first]["payload"].update(latency_s=40.0, wait_s=30.0)
    for e in events[first:]:
        e["t"] += 40.0
    (run / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    end = _make_gif().collect(run).ops[-1]
    assert end.llm_s == pytest.approx(sum(e["payload"]["latency_s"] for e in events if e["type"] == "llm_response"))
    assert end.llm_s < end.wall_s == pytest.approx(events[-1]["t"] - events[0]["t"])


def test_make_gif_requests_past_the_soft_cap_draw_in_the_warned_slots(tmp_path):
    """No shipped episode needs slots 11-15, so made-up longer runs check them (18: past the hard cap, the bar grows)."""
    mg = _make_gif()
    L = mg.layout()
    tools = ["view.preset", "candidate.inspect", "select.save", "measure.distance"]
    for n in (13, 15, 18):
        ep = _dashboard_episode(tmp_path)
        ep.ops = ep.ops[:1]
        for i in range(1, n + 1):
            t = "answer.final" if i == n else tools[i % 4]
            ep.ops.append(mg.Op(f"a:{i}", t, mg.family(t), "ok", f"{t}(x={i})", t, "ok", f"Step {i}.", llm_s=10.0 * i,
                                wall_s=11.0 * i, llm_calls=i, tokens=1000 * i, req=i))
        ep.steps = [mg.Step(j, None, None, final=j == n) for j in range(n + 1)]
        x0, y0, x1, _ = L.prog
        white = []
        for k in (10, n):
            im = mg.chrome(L)
            mg.draw_progress(ImageDraw.Draw(im), L, ep, k)
            slots = np.asarray(im.crop((x0, y0 + 40, x1 - 192, y0 + 80)))
            white.append(int((slots == mg.ANSWER_RGB).all(axis=2).sum()))
        assert white[1] > white[0] + 100                  # the answer's slot is filled once reached
