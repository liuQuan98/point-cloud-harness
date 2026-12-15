# The GUI

`pch gui` opens an Open3D window over the same engine as the command line. The left side is the point cloud, with
the agent's camera drawn into it. The right side is the workspace panel: the task, the controls, a timeline with one
plain sentence per step, the chat, approvals and the final answer. You can run an agent, take actions yourself, or
replay a recorded run. The window needs a display; on a headless machine `pch gui` says so and exits (use
`pch run` and `pch replay --html` there).

The episode GIFs in the README and in [VISUALIZATIONS.md](VISUALIZATIONS.md) are not this window: they are replay
GIFs that `scripts/make_gif.py` renders offline from a recorded run, with a different layout.

## Starting it

```bash
pch gui --scene synthetic:table_chairs                       # explore a built-in scene; act yourself
pch gui --scene synthetic:boxes3 --llm mock:samples/synthetic_boxes/mock.txt \
    --task "Which box is the tallest? Ground it in your answer."              # watch a scripted run (no key)
pch gui --scene scannet:scene0011_00 --llm openai:MODEL --edit               # a live model, edits allowed
pch gui --replay samples/scanrefer_black_chair                               # replay a recorded run
```

Without `--llm` the GUI is in manual mode: type `pch/1` actions into the message box and click **Execute**. With a
mock model, each reply takes one second (`--mock-delay`), so you can watch and interrupt. A live route sends at most
`--max-requests` requests per run (default 10). `--task-file F --task-id ID` loads a task with its scene, budget and
initial view.

## Mouse and keys

- Left-drag orbits, the wheel zooms, right- or middle-drag pans.
- Click into the 3D view, then `+` / `-`: bigger or smaller points (1 to 10 px). This changes only your view; the
  agent's images never change.
- **Ctrl+click** a point: a hint for the agent (see below).

## Running an agent

Type a task in the message box (or pass `--task`) and click **Run**. **Step** runs one model reply at a time.
**Pause** holds the next reply, **Resume** continues, **Cancel** stops the run; the window stays responsive while
the model is thinking, and a cancelled reply is discarded without being executed. **New run** starts over on the same
scene. The track, edit and effort selectors apply to the next run.

The timeline shows one sentence per step, for example `Split the scene into 14 candidate parts (components); 12 are
numbered in the image.` Click a line to read it in full, with the raw details (tool, arguments and result as JSON,
the agent's memo, warnings) and small images of what the agent saw. `[1 img]` marks a step with an image, `[W]` a
warning. A rejected action reads `Rejected (...): <reason> - the agent will retry.` The budget line counts the
requests left.

## Watching the agent

- **Camera glyph and frustum** (magenta): where the agent's camera is and what it sees. An orthographic view draws
  the frustum as a box. After each view action the glyph glides to the new pose; if the agent moves faster than
  the animation, it speeds up to catch up and never skips a pose.
- **Camera path** (checkbox `path`): a smooth curve through every camera position so far, coloured from pale blue
  (oldest) through green to yellow (newest). At the end of a run a yellow ball marked `END` sits at the final pose.
- **Trail** (checkbox `trail`): faded glyphs at earlier camera poses. Click one to select that step.
- **Highlight** (checkbox `highlight`): saved selections and objects are tinted, with a small legend at the
  bottom left (one line per entry, e.g. `obj:1 'chair'`).
- **Observer** (checkbox `observer`, situated questions only): a teal cone at eye height where the observer stands,
  pointing where they face.
- **Crop** (checkbox `crop`): the box of an active crop.

## Agent view

Click **Agent view** to see exactly what the model saw.

- **exact:** the agent's own image, scaled to fit the 3D area and centred on grey; a banner names the render
  (`AGENT VIEW r:7`). Switch the variant to `marked` on a step with candidate marks to see the numbers the model saw.
  If an edit changed the scene after a render, the banner says so.
- **locked:** the live 3D scene from the agent's exact camera, with its point size, crop and highlights. Drag to
  orbit about the point the agent was looking at; click the step's timeline line again to snap back. The exact
  image is the reference: the locked view lacks the scale bar and axis glyph.

Click **Agent view** again to get your own camera back where you left it.

**Follow latest** (ticked by default): the timeline and the agent view jump to each new step. Clicking an older line,
a thumbnail or a trail glyph unticks it, so that step stays on screen while the agent keeps working. Tick it again to
catch up.

## Approving edits

With `--edit` (or the `edit` box ticked), the agent may move or delete points. Each edit waits for you, with an
orange box in plain words, for example `The agent asks to MOVE obj:1 ('chair', 2,310 points) 0.30 m along +x (world
frame).` **Approve** applies it to the working copy of the scene (never to the dataset files; the agent can undo
it). **Deny** leaves the scene unchanged and tells the agent. Untick **Ask me before edits** to approve edits
automatically; the timeline then marks them `(auto-approved)`.

## Hints

Ctrl+click a point in the 3D view (not in Agent view): a small cyan sphere marks it, and the line under the chat shows
the point id, its coordinates and the pixel. Type a message and press Enter or **Send**: the message and the hint
(the point and your current view) go to the agent with its next observation. A hint made before an edit is refused
after it; click again.

## The outcome panel

When a run ends, a banner appears under the task: **FINISHED** (green) with the answer, the agent's confidence and its
stated limitations; **NO ANSWER** (orange) when the request budget ran out; **CANCELLED** (grey); **FAILED** (red)
for an infrastructure error. Grounded answers are drawn in red in the 3D view, with a box and a label such as
`target 'chair' 0.55 x 0.60 x 0.85 m`; the panel lists each grounded handle with its point count and box size.

## Replay and stepping back

`pch gui --replay RUN_DIR` plays a run directory back: the same timeline, chat and images as the live run, with
nothing executed. A playback bar offers **< Step back**, **Step forward >**, `step k of N` and a slider. Stepping
back shows the scene as it was at that step: the timeline up to it, its image in Agent view, the camera path and
highlights up to that point; the outcome appears again at the last step. At the end of a live run the same bar lets
you step back through it; **New run** leaves playback.

Replays of ScanNet runs load the scene from your own ScanNet copy ([DATA.md](DATA.md#scannet)) and check that it
matches the recording. In replay the 3D view shows the scene as loaded; edits made during the run are visible in the
agent's images. Mask3D runs replay without Mask3D: the candidate sets are stored in the run directory.

## Ground truth and verdicts (benchmark runs)

The GUI can show what the benchmark expects, for people only; the agent never sees it.

- **Shipped samples:** replaying a sample shows its reference answer and the verdict of the recorded answer (from the
  sample's `expected.json`).
- **Your benchmark runs:** replay a run directory inside an experiment (`pch gui --replay
  outputs/eval/bench/<exp>/<bench>/<item>`). The GUI finds the experiment's task file and offers **Show ground
  truth**: the reference answers, or for grounding items the referred objects in green with their boxes, and a
  verdict line under the metric (for example `Correct under Acc@0.25 (also under Acc@0.5): box IoU 0.74 with the
  referred object.`). Caption metrics are corpus-level and have no per-item verdict.
- **Live benchmark tasks:** `--task-file <exp>/tasks.jsonl --task-id ID --private <exp>` adds the same toggle.

The toggle needs the evaluator (`pcharness/eval/`); without it the GUI works the same and simply does not show the
toggle.

Run displays specific to benchmark tasks: the full question stays in the header (multiple-choice options included);
for Scan2Cap the given object is cyan in the 3D view and the steps say whether it was in view; view steps that
placed markers show numbered magenta crosshairs `m1`, `m2`, ... in the agent's image.

## Verbose on and off

The **Verbose** checkbox (top right) switches between the full panel and a minimal one in plain words: the task,
the controls, the step sentences, the final answer, approvals and the message box, with no handles, JSON, tool
names, coordinates or budget numbers. Both modes work during a run and in replay.

## Known limits

- Open3D's GUI font has no typographic characters, so all text in the window is plain ASCII (`-` for dashes, ` deg`
  for degrees, straight quotes), including the model's own answer.
- The panel keeps Open3D's dark theme; only the 3D view is white.
- The mouse wheel in a locked orthographic view may turn it into a perspective view (Open3D's own zoom). Click the
  step's line again for the exact view.
- Everything except the window itself (view model, controller, camera maths, sentences, replay stepping) is unit
  tested headless; the window is tested by hand.
