"""Terminal approvals for destructive commands, bound to the approval token.

:class:`TerminalApprovals` is a lossless bus subscriber. On ``approval_requested`` it decides, in this order:

1. a queued scripted decision (``:approve`` / ``:deny`` lines in manual mode), else
2. an interactive y/n prompt (only when the session is interactive), else
3. nothing: the engine's policy decides (:func:`approval_policy`: ``AutoDeny`` unless ``--approve-all``).

Decisions 1 and 2 go through ``Engine.resolve_approval(token, approve)`` with the token from the event, so the
engine's revision check (a token voided by an intervening commit) still applies.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Callable

from pcharness.contracts import Event, EventType


def approval_policy(interactive: bool, approve_all: bool) -> Any:
    """``AutoApprove`` with ``approve_all``; ``AskHuman`` when interactive (the prompt resolves synchronously);
    otherwise ``AutoDeny`` (the safe default for unattended runs)."""
    from pcharness.runtime import AskHuman, AutoApprove, AutoDeny

    if approve_all:
        return AutoApprove()
    if interactive:
        return AskHuman(timeout_s=600.0)
    return AutoDeny()


class TerminalApprovals:
    """Subscriber that answers approval requests (see module docstring). ``ask(prompt) -> str`` reads one line
    (``input`` for a TTY); None disables prompting."""

    def __init__(self, engine: Any, ask: Callable[[str], str] | None = None,
                 say: Callable[[str], Any] | None = None) -> None:
        self.engine = engine
        self.ask = ask
        self.say = say or (lambda s: None)
        self.queue: deque[bool] = deque()

    def queue_decision(self, approve: bool) -> None:
        """Queue a decision for the next approval request (or apply it now to one already pending)."""
        pending = self.engine.pending_approvals
        if pending:
            ok = self.engine.resolve_approval(pending[0], approve)
            self.say(f"{pending[0]}: {'approved' if approve else 'denied'}{'' if ok else ' (not applied)'}")
            return
        self.queue.append(bool(approve))
        self.say(f"next approval request will be {'approved' if approve else 'denied'}")

    def __call__(self, ev: Event) -> None:
        if ev.type != EventType.APPROVAL_REQUESTED:
            return
        token = ev.payload.get("token")
        if not token:
            return
        if self.queue:
            self.engine.resolve_approval(token, self.queue.popleft())
            return
        if self.ask is None:
            return
        p = ev.payload
        prompt = f"approve {p.get('kind')} [{token}]: {p.get('summary') or p.get('payload')}? [y/N] "
        try:
            answer = self.ask(prompt)
        except (EOFError, KeyboardInterrupt):
            answer = "n"
        self.engine.resolve_approval(token, answer.strip().lower() in ("y", "yes"))
