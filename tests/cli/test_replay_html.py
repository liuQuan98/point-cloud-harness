"""``replay.html`` shows the question, the full final answer, the GUI's plain step sentences, the agent's
memos, the verdict with a link back to the review index, inlined thumbnails linking to the full PNGs, and marks
renders that were never shown to the agent."""

from __future__ import annotations

import json
import re
from pathlib import Path

from pcharness.agent import Agent, ImageRetention, PromptConfig, ScriptPolicy
from pcharness.agent.backends import run_budget
from pcharness.cli.replay import write_html
from pcharness.llm import MockLLM
from pcharness.runtime import RunReader
from pcharness.runtime.fakes import make_fake_engine

TOP = 'view.preset {"preset":"top"}'
FRONT = 'view.preset {"preset":"front"}'
LONG = "the wooden chair " + "next to the long table by the window " * 6 + "in the corner"


def _episode(run_dir: Path, lines: list[str], **kw) -> None:
    pol = ScriptPolicy(lines)

    def fn(messages):
        text = pol(messages)
        if text is None:
            return None
        out = []
        for line in text.splitlines():
            env = json.loads(line)
            env["memo"] = f"why {env['action_id']}"
            out.append(json.dumps(env))
        return "\n".join(out)
    eng = make_fake_engine(run_dir, max_batch=4, **kw)
    Agent(eng, MockLLM(fn, budget=run_budget(6, 12), max_attempts=1), PromptConfig(), ImageRetention()).run(
        "find it", max_requests=6)
    eng.close()


def test_replay_html_review_content(run_dir):
    final = ('answer.final {"answer":"' + LONG + '","grounding":[],"confidence":0.4,"limitations":"mock"}')
    _episode(run_dir, [f"{TOP} ;; {FRONT}", final], max_batch_images=1)
    man = json.loads((run_dir / "run.json").read_text())
    man["config"]["question"] = "Where is the chair?\nA. left\nB. right"
    (run_dir / "run.json").write_text(json.dumps(man))
    out = run_dir / "replay.html"
    page = write_html(RunReader(run_dir), out, verdict="Wrong (EM-R).", verdict_ok=False,
                      index_href="../../../index.html").read_text()
    assert "<b>Question:</b> Where is the chair?<br>A. left<br>B. right" in page
    assert LONG in page and len(LONG) > 140                     # the full answer, not the printer's 140-char cut
    assert "<div class='verdict bad'><b>Verdict:</b> Wrong (EM-R).</div>" in page
    assert "href='../../../index.html'" in page and "back to the review index" in page
    assert "memo: why a:1" in page and "memo: why a:2" in page and "memo: why a:3" in page
    assert "Looked at the room from the top (plan view)." in page    # the GUI's plain sentences
    assert "(2/2) Looked at the room from the front" in page
    # thumbnails inlined (JPEG), each linking to its full PNG next to the run
    links = re.findall(r'<a href="([^"]+)"><img src="data:image/jpeg;base64,', page)
    assert links and all((run_dir / x).is_file() for x in links) and "data:image/png" not in page
    # the second render of the batch went over the reply's 1-image budget: drawn and labelled as never seen
    assert 'class="notshown"' in page and "NOT SHOWN to the agent" in page
    assert "not shown to the agent: r:" in page                 # and in the batch table
    assert page.count("<div") == page.count("</div>")
    size = out.stat().st_size
    assert size < 600_000, size


def test_replay_html_plain_links_and_inline_modes(run_dir):
    _episode(run_dir, [TOP, 'answer.final {"answer":"x","grounding":[],"confidence":0.4,"limitations":"m"}'])
    linked = write_html(RunReader(run_dir), run_dir / "a.html", thumbs=False).read_text()
    assert "data:image" not in linked and re.search(r'img src="renders/[^"]+\.png"', linked)
    inline = write_html(RunReader(run_dir), run_dir / "b.html", inline=True).read_text()
    assert "data:image/png;base64," in inline
    assert "<b>Final answer</b>" in inline and "<div class='verdict" not in inline   # no verdict outside a pack
