## C. Identity, wire forms, frames, freshness

@if T1
**Handles** (strings): `sel:n` saved selection; `obj:n` saved selection with a label hypothesis; `prev:n` unsaved
preview; `ps:n/c:k` candidate k of proposal set n; `r:n` render.
@endif
@if !T1
**Handles** (strings): `sel:n` saved selection; `obj:n` saved selection with a label hypothesis; `prev:n` unsaved
preview; `r:n` render.
@endif

@if T1
Mark numbers are valid only with the `render_id` of the image that shows them.

@endif
**Wire forms:**

- vector `[x, y, z]` (metres, numbers);
- box `{"min":[x,y,z],"max":[x,y,z]}`;
@if tool:relation.query !opt:ego_pose
- operand: handle or vector (a point);
@endif
@if tool:relation.query opt:ego_pose
- operand: handle, vector (a point) or `"ego"` (observer's eye);
@endif
@if !opt:batch
- pixel `[x, y]`: zero-based integers, origin top-left, x rightward, y downward, `0 ≤ x < width`, `0 ≤ y < height`;
@endif
@if opt:batch
- pixel `[x, y]`: zero-based integers from the top-left, x right, y down, `0 ≤ x < width`, `0 ≤ y < height`;
@endif
@if !opt:ego_pose
- frame `"world"` | `"camera:r:5"` | `{"ego":{"position":[x,y,z],"yaw_deg":θ}}`.
@endif
@if opt:ego_pose
- frame `"world"` | `"camera:r:5"` | `"ego"` (task pose) | `{"ego":{"position":[x,y,z],"yaw_deg":θ}}`.
@endif

**Frames** (all right-handed, metres):

@if tool:relation.query
- `world`: +Z up. +X and +Y are the dataset's horizontal axes. There is no "left" or "front" in `world`; use `along` or a
  camera/ego frame.
- `camera:<render_id>`: *right* = image +x, *up* = image −y, *forward* = viewing direction. `left_of`/`right_of`
  compare along *right*; `in_front_of` means closer to the camera.
- `ego`: forward = (cos θ, sin θ, 0), θ from +X toward +Y; left = (−sin θ, cos θ, 0); up = +Z. `in_front_of(a, b)`
  means a is further along forward than b.
@endif
@if !tool:relation.query
- `world`: +Z up. +X and +Y are the dataset's horizontal axes. There is no "left" or "front" in `world`.
- `camera:<render_id>`: *right* = image +x, *up* = image −y, *forward* = viewing direction.
- `ego`: forward = (cos θ, sin θ, 0), θ from +X toward +Y; left = (−sin θ, cos θ, 0); up = +Z.
@endif

**Freshness:**

- Every geometry edit increments `scene_rev`.
@if T1
@if !opt:batch
- Renders, proposal sets and previews are bound to the `scene_rev` they were made in and cannot be used after it
  changes.
@endif
@if opt:batch
- Renders, proposal sets and previews are usable only at the `scene_rev` they were made in.
@endif
@endif
@if !T1
- Renders and previews are bound to the `scene_rev` they were made in, and cannot be used after it changes.
  Re-render instead of retrying.
@endif
- Previews expire 3 observations after creation.
- Saved selections (`sel`/`obj`) keep stable point IDs across edits and follow moved points.
