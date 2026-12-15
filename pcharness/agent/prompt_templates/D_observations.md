## D. Reading observations

Every observation contains:

- `observation_id`, `action_id` (null if unsolicited);
- `run_status`, `scene_rev`, `status` (`ok` | `empty` | `error`), `state_changed`, `result`, `created`, `warnings`;
@if !opt:batch
- `images`: each with `index`, `render_id`, `variant`, `width`, `height`, `scene_rev`, `projection`, `camera`, and
  `marks` (mark number → candidate handle);
@endif
@if opt:batch
- `images`: each with `render_id`, `variant`, size, `scene_rev`, `projection`, `camera`, and `marks` (mark number →
  candidate handle);
@endif
@if opt:composite_first_view
- `o:0` may be one 2x2 overview: each tile is the render named in its label; use that `r:n` with tile-local pixels.
@endif
@if !opt:batch
- `view_state`: the agent camera, any active crop or cutaway, and the active proposal set;
@endif
@if opt:batch
- `view_state`: the agent camera, any crop or cutaway, and the active proposal set;
@endif
@if !opt:image_limits
- `ledger`: usable persistent handles with names, counts, boxes and validity, plus your memos.
@endif
@if opt:image_limits
- `ledger`: usable persistent handles with names, counts, boxes and validity, plus your memos. **It stays when
  images are evicted** (`[image r:n evicted: …]`).
@endif
@if !opt:batch !opt:image_limits
- `budget`: `requests_left` (responses you may still produce, *including your next one*), `must_finalize`.
@endif
@if !opt:batch opt:image_limits
- `budget`: `requests_left` (responses you may still produce, *including your next one*), `images_left`,
  `must_finalize`.
@endif
@if opt:batch !opt:image_limits
- `budget`: `requests_left` (replies you may still send, *including your next one*), `must_finalize`.
@endif
@if opt:batch opt:image_limits
- `budget`: `requests_left` (replies you may still send, *including your next one*), `images_left`, `must_finalize`.
@endif

@if !opt:batch
`empty` is a valid result with nothing found, not a failure. `PARTIAL_VISIBILITY` means a membership includes points
not visible in its `visibility_render`.
@endif
@if opt:batch
`empty` is a valid result with nothing found, not a failure. `PARTIAL_VISIBILITY`: a membership includes points not
visible in its `visibility_render`.
@endif
