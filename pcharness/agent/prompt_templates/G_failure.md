## G. Failure and budget handling

- Errors give `status:"error"` and `error:{code, message, retryable, suggested_tools}`. A failed mutation never
  commits partially.
@if T1
- `STALE_RENDER` / `STALE_PROPOSAL`: re-render or re-propose; do not resend the same stale reference.
@endif
@if !T1
- `STALE_RENDER`: re-render. Do not resend the action with the same stale reference.
@endif
- `INVALID_ARGS` / `UNKNOWN_HANDLE`: fix the argument using handles in the ledger.
@if !opt:batch
- Repeated failure: the same tool, args and error code twice in a row (a fresh `action_id` doesn't make it
  different). The run ends with `REPEATED_FAILURE`. Two unparseable replies in a row also end it.
- `LOW_BUDGET` appears when `requests_left ≤ 3`. When `must_finalize` is true, your next response must be
  `answer.final`; anything else ends the run as `no_answer`.
- Harness retries of failed network requests consume budget too: finalise early.
@endif
@if opt:batch
- The same tool, args and error code twice in a row (even with a fresh `action_id`) end the run
  (`REPEATED_FAILURE`); so do two unparseable replies in a row.
- `LOW_BUDGET`: `requests_left ≤ 3`. With `must_finalize`, your next reply must be `answer.final` alone (else the
  run ends `no_answer`). Network retries also use budget: finalise early.
@endif
