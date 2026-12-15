"""The timeline sentence for ``candidate.propose scale:"mask3d"`` (verbose and plain)."""

from __future__ import annotations

from pcharness.gui import narrate
from pcharness.gui.viewmodel import StepCard


def _card(status, args, result):
    return StepCard(key="a:1", actor="agent", tool="candidate.propose", args=args, status=status, result=result,
                    created=["ps:1"] if status == "ok" else [], warnings=[])


def test_mask3d_propose_sentences():
    c = _card("ok", {"scale": "mask3d"}, {"scale": "mask3d", "n_candidates": 37, "n_marked": 12})
    assert narrate.describe_card(c) == ("Asked the learned segmenter (Mask3D) for object masks: 37 candidates; 12 are "
                                        "numbered in the image.")
    assert narrate.plain_card(c) == narrate.describe_card(c)
    c = _card("ok", {"scale": "mask3d", "region": "sel:2"}, {"scale": "mask3d", "n_candidates": 1})
    assert narrate.describe_card(c).startswith("Asked the learned segmenter (Mask3D) for object masks inside ")
    assert narrate.describe_card(c).endswith(": 1 candidate.")
    c = _card("running", {"scale": "mask3d"}, {})
    assert "learned segmenter (Mask3D)" in narrate.describe_card(c)
    # other scales keep their wording
    c = _card("ok", {"scale": "fine"}, {"scale": "fine", "n_candidates": 5})
    assert narrate.describe_card(c) == "Split the scene into 5 candidate parts (fine)."
