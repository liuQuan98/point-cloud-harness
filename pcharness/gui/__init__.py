"""Open3D GUI front-end. Subscribes to engine events and pushes human input; contains no tool logic.

``pch gui --scene <id> [--replay RUN_DIR] [--llm mock:FILE|ROUTE[:MODEL]]``.

Headless, unit-tested layers (no display, no ``open3d.visualization.gui`` import):

- :mod:`.viewmodel`: events -> timeline cards, chat, budget meter, badges, approval card, control state per run
  state, agent-view mode, replay/scrub (playback only).
- :mod:`.controller`: engine + agent on a worker thread, events posted to the GUI main thread; run/step/pause/resume/
  cancel/approve/deny/chat/manual.
- :mod:`.hints`: Ctrl+click -> human-view snapshot -> exact pick -> hint bound to ``scene_rev``.
- :mod:`.agent_camera`: glyph, frustum, dash, crop box and trail picking geometry from ``Camera`` dicts.
- :mod:`.locked3d`: the locked-3D agent view (camera and styling from a ``RenderRecord``).
- :mod:`.viz`: GUI-only Open3D geometries (live cloud with selection legend, agent layer, outcome/GT overlays).
- :mod:`.narrate`: plain-English timeline sentences, error/warning wording, approval text.
- :mod:`.outcome`: the outcome panel per case (banner, answer, grounding, END pose).
- :mod:`.spline`: the agent camera path (C1 Hermite, tangents along the view directions; viridis).
- :mod:`.animate`: the glyph animator (clock-injectable; eased segments along the path, speed doubling).
- :mod:`.truth`: ground truth and verdicts through the evaluator process (``pcharness.eval.bench.gui_truth``,
  run as a subprocess; never imported), for display only. The evaluator is optional: without it the ground-truth
  toggle is hidden (:func:`.truth.evaluator_available`).

:mod:`.app` is the thin Open3D window; it imports Open3D's GUI lazily.
"""
