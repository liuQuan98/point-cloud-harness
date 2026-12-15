"""Execution engine shared by manual mode and the agent: validation, dispatch, approvals, cancellation,
observation building, event bus, transcript and artifacts.

Main entry points: :class:`Engine`, :class:`ToolContext` (what tools receive), the approval policies, the
parser/validator in :mod:`pcharness.runtime.protocol`, :class:`RunReader` (playback) and the message API in
:mod:`pcharness.runtime.message`.
"""

from pcharness.runtime.approval import ApprovalRequest, ApprovalToken, AskHuman, AutoApprove, AutoDeny
from pcharness.runtime.context import (
    Hint,
    PreviewEntry,
    ProposalCache,
    ProposalSetEntry,
    RenderEntry,
    ToolContext,
)
from pcharness.runtime.engine import DEFAULT_INITIAL_VIEW, Engine
from pcharness.runtime.errors import (
    ActionAborted,
    Cancelled,
    EngineError,
    IllegalTransition,
    ProtocolError,
)
from pcharness.runtime.events import EventBus, TranscriptWriter
from pcharness.runtime.interfaces import StoreLike, ToolRegistryLike
from pcharness.runtime.message import EngineClient, handle
from pcharness.runtime.observe import UNLIMITED_BUDGET, ImagePolicy
from pcharness.runtime.protocol import ResolveContext, parse_action, validate_action
from pcharness.runtime.replay import RunReader
from pcharness.runtime.state import CancelToken, RunStateMachine

__all__ = [
    "DEFAULT_INITIAL_VIEW", "UNLIMITED_BUDGET",
    "ActionAborted", "ApprovalRequest", "ApprovalToken", "AskHuman", "AutoApprove", "AutoDeny", "CancelToken",
    "Cancelled", "Engine", "EngineClient", "EngineError", "EventBus", "Hint", "IllegalTransition", "ImagePolicy",
    "PreviewEntry", "ProposalCache", "ProposalSetEntry", "ProtocolError", "RenderEntry", "ResolveContext",
    "RunReader", "RunStateMachine", "StoreLike", "ToolContext", "ToolRegistryLike", "TranscriptWriter",
    "handle", "parse_action", "validate_action",
]
