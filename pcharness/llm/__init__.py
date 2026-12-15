"""OpenAI-compatible LLM client, dispatch-time budgets, persistent ledger, request cache, mock/scripted LLM.

Every LLM call in the repository goes through this package. Services are routes in ``configs/llm.yaml``
(:mod:`pcharness.llm.routes`); a model is selected as ``ROUTE`` or ``ROUTE:MODEL``:

    client = LLMClient.from_config("openai:MODEL", budget=Budget(), ledger_path="outputs/llm_ledger.jsonl", cache=None)
    resp = client.complete(messages, GenConfig(), purpose="agent_step", run_id=run_id, cancel_token=token)

``MockLLM`` and ``ScriptedReplayLLM`` have the same interface and budget semantics and never use the network.
"""

from .base import BaseLLM, WaitPolicy
from .budget import Budget, BudgetStatus
from .cache import RequestCache
from .client import LLMClient, parse_completion, resolve_repo_path
from .ledger import Ledger
from .mock import MockLLM, MockReply, ScriptedReplayLLM, load_recorded_responses
from .routes import (LLMSpec, RouteError, RouteSettings, is_live_spec, load_route, no_llm_message, parse_llm_spec,
                     presets_text, resolve_route, route_names)
from .types import (REASONING_EFFORTS, STATUSES, CancelToken, GenConfig, ImagePart, LLMResponse, Message, TextPart,
                    request_hash)

__all__ = [
    "BaseLLM", "Budget", "BudgetStatus", "CancelToken", "GenConfig", "ImagePart", "LLMClient", "LLMResponse",
    "LLMSpec", "Ledger", "Message", "MockLLM", "MockReply", "REASONING_EFFORTS", "RequestCache", "RouteError",
    "RouteSettings", "STATUSES", "ScriptedReplayLLM", "TextPart", "WaitPolicy", "is_live_spec",
    "load_recorded_responses", "load_route", "no_llm_message", "parse_completion", "parse_llm_spec", "presets_text",
    "request_hash", "resolve_repo_path", "resolve_route", "route_names",
]
