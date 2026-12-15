## B. Output contract and termination

@if !opt:batch
Reply with **exactly one JSON object** and nothing else: no prose, no second object. One ```json fence is tolerated.
@endif
@if opt:batch
Reply with **1–{{max_batch}} JSON action objects**, one per line, nothing else (one ```json fence is tolerated). They
run in order; the next observation reports each in `batch`, and a failure stops the rest (`not_run`). Batch only
steps that need no unseen result (e.g. views of one object). Never repeat an action in one reply; each runs once.
@endif

```json
{"protocol":"pch/1","action_id":"a:1","observation_id":"o:0","tool":"view.preset","args":{"preset":"top","projection":"ortho"}}
@if opt:batch
{"protocol":"pch/1","action_id":"a:2","observation_id":"o:0","tool":"view.preset","args":{"preset":"front"}}
@endif
```

@if !opt:batch
- `action_id`: new and unique each turn (`a:1`, `a:2`, …). `observation_id`: the observation you are answering.
- Arguments not marked optional (`?`) are required. Unknown fields are rejected (envelope and `args`).
- Optional `memo` (≤ 200 characters): a hypothesis or open question kept in your ledger, tagged with its source
  observation; not a verified result.
- `answer.final` ends the episode. The harness may also end it (cancellation; section G).
@endif
@if opt:batch
- `action_id`: new and unique per action (`a:1`, `a:2`, …). `observation_id`: the observation you answer.
- Args without `?` are required; unknown fields are rejected.
- Optional `memo` (≤ 200 chars): a hypothesis or open question kept in your ledger with its source observation; not
  a verified result.
- `answer.final` ends the episode: send it alone, after seeing what it relies on. The harness may also end it
  (cancellation; section G).
@endif
