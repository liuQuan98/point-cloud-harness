"""Offline LLMs with the exact ``complete()`` interface and budget/ledger/cancel semantics of :class:`LLMClient`.

``MockLLM`` serves scripted replies (tests and development); ``ScriptedReplayLLM`` replays the model texts
recorded as ``llm_response`` events in a run's ``events.jsonl``. Neither touches the network or the API key.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence, Union

from .base import AttemptOutcome, BaseLLM
from .budget import Budget
from .types import GenConfig, Message, request_hash, wait_or_cancel


@dataclass(frozen=True)
class MockReply:
    """One scripted attempt result.

    - ``kind="response"`` with ``status`` success|truncated|refusal returns ``text``;
    - ``kind="retryable"`` simulates a transport error/429/5xx (retried and charged like the real client);
    - ``kind="fatal"`` simulates a non-retryable API failure;
    - ``delay_s`` simulates an in-flight request: a cancel during the delay yields ``cancelled`` and the text is
      discarded.
    - ``error_kind`` (failures) replaces the default ``mock_<kind>``, e.g. ``out_of_credit`` (an account state);
      ``error`` replaces the default error text.
    ``usage`` None means a deterministic estimate (chars/4 plus 364 prompt tokens per image).
    """

    text: str | None = None
    status: str = "success"
    kind: str = "response"
    finish_reason: str | None = None
    usage: dict[str, int] | None = None
    delay_s: float = 0.0
    http_status: int | None = None
    retry_after_s: float | None = None
    error_kind: str | None = None
    error: str | None = None


ScriptItem = Union[str, MockReply]


def _estimate_usage(messages: list[Message], text: str | None) -> dict[str, int]:
    prompt = sum(len(m.text()) // 4 + 364 * len(m.images()) for m in messages)
    completion = len(text or "") // 4
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}


class MockLLM(BaseLLM):
    """Scripted LLM. ``script`` is a list consumed one item per *attempt*, or a callable
    ``fn(messages) -> str | MockReply`` called per attempt. An exhausted list yields ``api_failure``.

    Budgets are enforced exactly as in :class:`LLMClient` (default :class:`Budget`, in-memory ledger unless
    ``ledger_path`` is given). Every attempt's messages are kept in :attr:`requests` for inspection.
    """

    def __init__(self, script: Sequence[ScriptItem] | Callable[[list[Message]], ScriptItem], *,
                 budget: Budget | None = None, ledger_path: str | Path | None = None, model: str = "mock",
                 route: str = "mock", sleep: Callable[[float, Any], bool] | None = None, **kw: Any) -> None:
        super().__init__(model=model, route=route, budget=budget, ledger_path=ledger_path,
                         sleep=sleep or (lambda s, tok: False), **kw)
        self._fn = script if callable(script) else None
        self._items = list(script) if not callable(script) else []
        self._i = 0
        self.requests: list[list[Message]] = []
        self.gens: list[GenConfig] = []

    @property
    def remaining(self) -> int:
        """Unconsumed scripted items (0 for a callable script)."""
        return max(0, len(self._items) - self._i)

    def _next(self, messages: list[Message]) -> ScriptItem | None:
        if self._fn is not None:
            return self._fn(messages)
        if self._i >= len(self._items):
            return None
        item = self._items[self._i]
        self._i += 1
        return item

    def _send(self, messages: list[Message], gen: GenConfig, ctx: Any, cancel_token: Any,
              attempt: int) -> AttemptOutcome:
        self.requests.append(list(messages))
        self.gens.append(gen)
        item = self._next(messages)
        if item is None:
            return AttemptOutcome("fatal", error="MockLLM script exhausted", error_kind="script_exhausted")
        rep = MockReply(text=item) if isinstance(item, str) else item
        if rep.delay_s > 0 and wait_or_cancel(cancel_token, rep.delay_s):
            return AttemptOutcome("cancelled", status="cancelled", error="cancelled in flight")
        if rep.kind != "response":
            return AttemptOutcome(rep.kind, http_status=rep.http_status, error=rep.error or f"mock {rep.kind} failure",
                                  error_kind=rep.error_kind or f"mock_{rep.kind}", retry_after_s=rep.retry_after_s)
        finish = rep.finish_reason or {"truncated": "length", "refusal": "content_filter"}.get(rep.status, "stop")
        usage = rep.usage if rep.usage is not None else _estimate_usage(messages, rep.text)
        return AttemptOutcome("response", status=rep.status, text=rep.text, usage=dict(usage), finish_reason=finish,
                              model=self.model, http_status=rep.http_status or 200)


def load_recorded_responses(source: str | Path) -> list[dict[str, Any]]:
    """``llm_response`` event payloads, in ``seq`` order, from a run dir (its ``events.jsonl``) or a JSONL file."""
    p = Path(source)
    if p.is_dir():
        p = p / "events.jsonl"
    events = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        if raw.strip():
            ev = json.loads(raw)
            if ev.get("type") == "llm_response":
                events.append(ev)
    events.sort(key=lambda e: e.get("seq", 0))
    return [e.get("payload") or {} for e in events]


class ScriptedReplayLLM(MockLLM):
    """Replays the model texts recorded in a transcript (``llm_response`` events whose payload is
    :meth:`LLMResponse.to_event_payload`). Recorded ``success``/``truncated``/``refusal`` replies are returned with
    their text, usage and finish_reason; ``api_failure`` replays as a non-retryable failure; ``cancelled`` and
    ``budget_exhausted`` entries (no model text was applied) are skipped, since the replaying caller reproduces those.

    ``strict=True`` also checks each request's hash against the recorded ``request_hash`` (requires the same
    ``model`` and ``image_detail`` as the recording) and fails the call on divergence.
    """

    def __init__(self, run_dir: str | Path, *, strict: bool = False, model: str | None = None,
                 image_detail: str | None = "high", **kw: Any) -> None:
        payloads = [p for p in load_recorded_responses(run_dir)
                    if p.get("status") not in ("cancelled", "budget_exhausted")]
        self._payloads = payloads
        self.strict = strict
        rec_model = next((p.get("model") for p in payloads if p.get("model")), None)
        script = []
        for p in payloads:
            if p.get("status") == "api_failure":
                script.append(MockReply(kind="fatal"))
            else:
                script.append(MockReply(text=p.get("text"), status=p.get("status", "success"),
                                        finish_reason=p.get("finish_reason"), usage=p.get("usage") or {}))
        super().__init__(script, model=model or rec_model or "replay", route="replay", image_detail=image_detail,
                         **kw)

    def _send(self, messages: list[Message], gen: GenConfig, ctx: Any, cancel_token: Any,
              attempt: int) -> AttemptOutcome:
        idx = self._i
        if self.strict and idx < len(self._payloads):
            want = self._payloads[idx].get("request_hash")
            got = request_hash(self.model, messages, gen, self.image_detail)
            if want and want != got:
                self._i += 1
                return AttemptOutcome("fatal", error=f"replay diverged at response {idx + 1}: request hash "
                                      f"{got[:12]} != recorded {want[:12]}", error_kind="replay_diverged")
        return super()._send(messages, gen, ctx, cancel_token, attempt)


__all__ = ["MockLLM", "MockReply", "ScriptedReplayLLM", "load_recorded_responses"]
