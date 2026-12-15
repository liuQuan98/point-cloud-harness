# The `pch/1` protocol

The model controls the harness with `pch/1` actions: JSON objects that name a tool and its arguments. This page is
the reference for people writing their own scripts, mock files or manual sessions (`pch manual`), or reading a run
log. The model learns the same rules from its system prompt (`pch run --print-prompt` shows it), which is generated
from the same tool specs, so the two cannot diverge.

## An action

```json
{"protocol":"pch/1","action_id":"a:1","observation_id":"o:0","tool":"view.preset","args":{"preset":"top","projection":"ortho"}}
```

| field | meaning |
|---|---|
| `protocol` | always `"pch/1"` |
| `action_id` | new and unique for every action: `a:1`, `a:2`, ... |
| `observation_id` | the observation this action answers (`o:0` is the first one). An action for an older observation is refused (`STALE_OBSERVATION`). |
| `tool` | a tool of the run's track (table below) |
| `args` | the tool's arguments; arguments without `?` are required |
| `memo` | optional, at most 200 characters: a hypothesis or open question kept in the ledger with its source observation (not a verified result) |

Unknown fields are rejected, in the envelope and in `args`; nothing is repaired or guessed. A model reply holds 1 to
`--max-batch` actions (default 4), one JSON object per line, and nothing else (one ```` ```json ```` fence is
tolerated). The actions run in order; the next observation reports each one in `batch`, and a failure stops the rest
(`not_run`). `answer.final` ends the episode and must be sent alone. In `pch manual` you type one action per line;
`--llm mock:FILE` files may also use the short form `tool {"arg": ...}` per line (see
`samples/synthetic_boxes/mock.txt`), which the mock model completes into full actions.

## Handles

| handle | what it is |
|---|---|
| `r:n` | a render (an image the agent was shown) |
| `prev:n` | an unsaved preview selection (from a pick, region, grow, combine ...); expires 3 observations after creation |
| `ps:n/c:k` | candidate k of proposal set n (`candidate.propose`) |
| `sel:n` | a saved selection |
| `obj:n` | a saved selection with a label hypothesis |

Mark numbers in an image are valid only together with that image's `render_id`. Saved selections keep stable point
ids across edits and follow moved points.

## Wire forms and frames

- vector `[x, y, z]` in metres; box `{"min":[x,y,z],"max":[x,y,z]}`;
- pixel `[x, y]`: zero-based integers from the top-left corner, x to the right, y down;
- operand (distances, relations): a handle, a point `[x, y, z]`, or `"ego"` (the observer's eye, situated tasks);
- frame: `"world"`, `"camera:r:5"` (the camera of render `r:5`), `"ego"` (the task's observer pose) or
  `{"ego":{"position":[x,y,z],"yaw_deg":θ}}`.

All frames are right-handed, in metres. `world`: +Z up, +X and +Y are the dataset's horizontal axes (there is no
"left" or "front" in `world`). `camera:<render>`: right = image +x, up = image -y, forward = the viewing direction.
`ego`: forward = (cos θ, sin θ, 0) with θ from +X toward +Y, left = (-sin θ, cos θ, 0), up = +Z.

**Freshness.** Every geometry edit increments `scene_rev`. Renders, proposal sets and previews can only be used at
the `scene_rev` they were made in (`STALE_RENDER`, `STALE_PROPOSAL`); re-render instead of retrying.

## Observations

After each reply the agent receives one observation: `observation_id`, `action_id`, `run_status`, `scene_rev`,
`status` (`ok`, `empty` or `error`), `state_changed`, `result` (per action in `batch`), `created` handles,
`warnings`, the new `images` (each with its `render_id`, variant, size, camera and `marks`: mark number -> candidate
handle), `view_state` (camera, crop, active proposal set), the `ledger` (persistent handles with names, counts,
boxes and validity, plus the memos) and the `budget` (`requests_left`, including the next reply, and
`must_finalize`). `empty` is a valid result with nothing found, not a failure. An error carries a `code`, a message,
whether it is `retryable` and `suggested_tools`.

Error codes: `INVALID_JSON`, `INVALID_ENVELOPE`, `MULTIPLE_ACTIONS`, `PROSE_OUTSIDE_JSON`, `UNKNOWN_TOOL`,
`TOOL_NOT_IN_TRACK`, `INVALID_ARGS`, `UNKNOWN_HANDLE`, `STALE_RENDER`, `STALE_PROPOSAL`, `STALE_OBSERVATION`,
`STALE_STATE`, `PRECONDITION_FAILED`, `APPROVAL_REQUIRED`, `APPROVAL_DENIED`, `CANCELLED`, `BUDGET_EXHAUSTED`,
`TOOL_TIMEOUT`, `REPEATED_FAILURE`, `INTERNAL`, `BATCH_TOO_LONG`, `FINAL_IN_BATCH`, `NO_POSE`.

## Tracks

A run's track decides which tools exist: **T0** (views, picking, selections, the answer), **T1** (T0 plus
candidates, region and grow selections, measurement and relations; the default) and **edit** (`--edit`: moving,
deleting and undo, each move or delete approved by a person). Some rows appear only when they apply: `view.ego` in
tasks with an observer pose, and the `mask3d` scale of `candidate.propose` when Mask3D masks are loaded for the run.

## Tool reference

Generated from the tool specs (`pcharness/tools/specs.py`) by `pcharness/tools/promptdoc.py`, for track T1 with edits
on and every optional row shown.

Render tools return 1 image (`marked` if a proposal set is active, else `clean`); `variants:["clean","marked"]`
gives 2. View `markers`: up to 8 world points `[[x,y,z],...]` drawn as magenta crosshairs `m1`...; results give each
marker's `pixel` (null: off-screen) and whether it is `occluded`.

| Tool | Track | Args | Semantics |
|---|---|---|---|
| `view.preset` | T0 | `preset: "top"\|"front"\|"back"\|"left"\|"right"\|"oblique"`, `projection?: "ortho"\|"perspective"` (default ortho if top), `focus?: handle\|vector`, `radius_m?: 0.2..50`, `variants?`, `markers?` | Tightly framed view of the scene or the focus. top+ortho: plan view, +X right, +Y up, scale bar. front looks along +Y, left along +X. |
| `view.set` | T0 | `eye: vector`, `target: vector`, `up?: vector` (default [0,0,1]), `fov_v_deg?: 20..90`, `ortho_height_m?: 0.2..50`, `variants?`, `markers?`; exactly one of fov_v_deg / ortho_height_m | Absolute agent camera. |
| `view.orbit` | T0 | `d_yaw_deg?: -180..180`, `d_pitch_deg?: -80..80`, `zoom?: 0.25..4` (>1 moves closer), `variants?`, `markers?` | Orbits the agent camera about its target. |
| `view.ego` | T0 | `d_yaw_deg?: -180..180` (+ left), `d_pitch_deg?: -60..60` (+ up), `fov_v_deg?: 30..100`, `variants?`, `markers?` | Observer's view from the task pose, eye 1.6 m above the floor. |
| `view.crop` | T0 | `box?: box`, `clear?: true`, `cutaway?: "auto"\|"none"`; exactly one of box / clear | Render-only: points outside are hidden and unpickable until cleared. |
| `select.pick` | T0 | `render_id: handle`, `pixel: pixel`, `radius_px?: 0..16` (default 0) | One visible point -> prev:n with its world xyz: the hit nearest the pixel centre within the radius. No hit -> empty. |
| `select.save` | T0 | `source: "prev:n"\|"ps:n/c:k"`, `name: string`, `label?: string`, `confidence?: 0..1` | Persists as sel:n (obj:n with label). |
| `select.show` | T0 | `handles: [handle] (1..6)`, `preset?: as view.preset` | One render with these memberships in distinct tints, the rest dimmed. Keeps the agent camera; preset frames the union. |
| `candidate.propose` | T1 | `scale: "planes"\|"fine"\|"coarse"\|"components"\|"mask3d"`, `region?: box\|handle` | New immutable set ps:n (in region if given), active for marks; renders the agent view. fine: small patches; coarse: merges with children; components: connected non-planar clusters. Marks: <=12 candidates (>=50 points, >=30 visible px), most visible first. |
| `candidate.inspect` | T1 | `render_id?: handle`, `marks?: [int] (1..6)`, `handles?: [handle] (1..6)`, `mode?: "context"\|"isolated"` (default context); exactly one of render_id+marks / handles | Stats (n, size, z-range, planarity, visible fraction) + 1 highlighted close-up framing the union. |
| `candidate.children` | T1 | `handle: "ps:n/c:k"` | Finer candidates (a wall's flush parts: boards, panels); no render. |
| `select.from_candidates` | T1 | `render_id?: handle`, `marks?: [int] (1..6)`, `handles?: ["ps:n/c:k"] (1-6)`; exactly one of render_id+marks / handles | Union -> prev:n. |
| `select.grow` | T1 | `seeds: [handle]`, `negative?: [handle]`, `max_radius_m?: 0.05..5` (default 1) | Grows seeds against negatives over geometry and colour -> prev:n; may include occluded points (reported). |
| `select.combine` | T1 | `op: "union"\|"intersect"\|"subtract"`, `a: handle`, `b: handle` | -> prev:n (a op b) or status empty. |
| `select.region` | T1 | `render_id: handle`, `box?: [x0,y0,x1,y1]`, `polygon?: [pixel] (3..16)`, `snap?: "none"\|"candidates"` (default none); exactly one of box / polygon | Visible points in the shape -> prev:n. snap candidates: whole fine candidates >=60% inside (may add occluded points). |
| `measure.distance` | T1 | `a: operand`, `b: operand`, `definition: "centroid"\|"nearest"\|"box_gap"` | Metres between active points (centroids, nearest pair or AABB gap). |
| `measure.box` | T1 | `handle` | World AABB, size, centroid, n_active/n_total. |
| `measure.height` | T1 | `handle`, `reference?: "floor_fit"\|"z0"` (default floor_fit) | Height range above floor_fit (lowest large horizontal plane) or world z. |
| `relation.query` | T1 | `a: operand`, `b: operand`, `predicate: "left_of"\|"right_of"\|"in_front_of"\|"behind"\|"above"\|"below"\|"near"\|"along"`, `frame: frame`, `definition?: "centroid"\|"box"` (default centroid), `threshold_m?: 0..50`, `axis?: "+x"\|"-x"\|"+y"\|"-y"` (along only) | holds and a signed margin_m along the predicate axis (>0 iff holds). box: point extents along the axis (gap for near). along: a further along axis than b. |
| `edit.transform` | edit | `handle: "sel:n"\|"obj:n"`, `translate?: vector`, `rotate_z_deg?: -360..360` (CCW from above), `frame?: frame` (default world), `pivot?: vector` (default membership centroid), `variants?: ["before","after"]`; at least one of translate / rotate_z_deg | Rotates about the pivot, then translates (in frame). Needs approval. 1 after image + affected_selections. |
| `edit.delete` | edit | `handle: "sel:n"\|"obj:n"` | Deactivates the points (undoable). Needs approval. |
| `edit.undo` | edit | `{}` | Reverts the last geometry edit. |
| `answer.final` | all | `answer: string`, `grounding: [{"handle":handle,"role":"target"\|"reference"\|"other"}] (0..12)`, `confidence: 0..1`, `limitations: string`, `abstain?: bool` | Saves prev/candidate handles as sel:n. Empty grounding: limitations say why. |

## A short exchange

From the worked examples in the system prompt (observations abbreviated):

```text
OBS o:3  status ok  scene_rev 0  images: [1] r:4 marked 640x478, marks {"1":"ps:1/c:1",…,"6":"ps:1/c:6"}  budget {requests_left:6}
```
```json
{"protocol":"pch/1","action_id":"a:4","observation_id":"o:3","tool":"candidate.inspect","args":{"render_id":"r:4","marks":[2,5],"mode":"context"}}
```
```text
OBS o:4  status ok  result {"ps:1/c:2":{"n":2210,"size_m":[0.61,0.58,0.93],"visible_fraction":0.62},"ps:1/c:5":{"n":410,"size_m":[0.12,0.10,0.45]}}  images: [1] r:5 highlight …
```
```json
{"protocol":"pch/1","action_id":"a:5","observation_id":"o:4","tool":"select.save","args":{"source":"ps:1/c:2","name":"stool"},"memo":"c:5 looks like a lamp base, not part of the stool"}
```
```text
OBS o:5  status ok  created ["sel:1"]  ledger {"sel:1":{"name":"stool","n_active":2210,"valid":true}} …
```
```json
{"protocol":"pch/1","action_id":"a:6","observation_id":"o:5","tool":"answer.final","args":{"answer":"The selected candidate appears to be a stool.","grounding":[{"handle":"sel:1","role":"target"}],"confidence":0.7,"limitations":"The selection's completeness is unverified (62% visible); this does not establish a room-wide stool count."}}
```

The golden test cases in `pcharness/testing/golden_cases/` show valid and invalid actions with the error each one
gets.
