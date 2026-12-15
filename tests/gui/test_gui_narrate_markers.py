"""Plain sentences for coordinate markers and for point / observer operands, the ``NO_POSE`` error words, and the CLI
printer's marker summary."""

from __future__ import annotations

import io

from pcharness.contracts import ERROR_CODES
from pcharness.gui import narrate
from pcharness.gui.viewmodel import StepCard


def _card(tool, args, result, status="ok"):
    return StepCard(key="a:1", actor="agent", tool=tool, args=args, status=status, result=result, created=[],
                    warnings=[])


MARKERS = [{"id": "m1", "xyz": [1, 2, 0.5], "pixel": [10, 20], "occluded": False},
           {"id": "m2", "xyz": [9, 9, 9], "pixel": None, "occluded": False},
           {"id": "m3", "xyz": [1, 1, 0.2], "pixel": [30, 40], "occluded": True}]


def test_view_sentences_name_the_markers():
    c = _card("view.preset", {"preset": "top", "markers": [m["xyz"] for m in MARKERS]},
              {"preset": "top", "projection": "ortho", "markers": MARKERS})
    s = narrate.describe_card(c)
    assert s == ("Looked at the room from the top (plan view). Marked 3 points with magenta crosshairs (m1, m2, m3); "
                 "m2 was outside the picture and m3 was hidden behind something.")
    assert narrate.plain_card(c) == s
    one = _card("view.set", {"eye": [0, 0, 3], "target": [1, 1, 0], "fov_v_deg": 60, "markers": [[1, 2, 0.5]]},
                {"markers": MARKERS[:1]})
    assert narrate.describe_card(one).endswith("Marked 1 point with magenta crosshairs (m1).")
    for tool in ("view.orbit", "view.ego"):
        assert "Marked 1 point" in narrate.describe_card(_card(tool, {"markers": [[1, 2, 0.5]]},
                                                                 {"markers": MARKERS[:1]}))
    assert "Marked" not in narrate.describe_card(_card("view.preset", {"preset": "top"}, {"preset": "top"}))


def test_operand_sentences():
    c = _card("measure.distance", {"a": "ego", "b": [1.0, 2.0, 0.5], "definition": "centroid"},
              {"distance_m": 2.345, "a": {"ego": [0, 0, 1.6]}, "b": {"point": [1.0, 2.0, 0.5]}})
    s = narrate.describe_card(c)
    assert s.startswith("Measured the distance between the observer and the point (1.00, 2.00, 0.50): "), s
    c = _card("relation.query", {"a": "sel:1", "b": "ego", "predicate": "left_of", "frame": "ego"},
              {"holds": True, "margin_m": 0.4})
    assert narrate.describe_card(c).startswith("Checked whether sel:1 is ") and "the observer" in \
        narrate.describe_card(c)
    assert narrate.operand_name([0, 1, 2]) == "the point (0.00, 1.00, 2.00)"


def test_no_pose_error_words():
    assert "NO_POSE" in ERROR_CODES and "NO_POSE" in narrate.ERROR_WORDS
    assert "observer pose" in narrate.error_reason("NO_POSE", 'operand "ego" needs an observer pose')


def test_printer_lists_markers():
    from pcharness.cli.printer import EventPrinter
    from pcharness.contracts.events import Event

    p = EventPrinter(io.StringIO())
    ev = Event(seq=1, run_id="r", t=0.0, type="observation", action_id="a:2",
               payload={"observation_id": "o:2", "status": "ok", "result": {"markers": MARKERS}})
    line = p.format(ev)
    assert "markers m1 [10, 20], m2 off-screen, m3 [30, 40] occluded" in line
