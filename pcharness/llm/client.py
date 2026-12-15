"""HTTP client for OpenAI-compatible chat-completions services (httpx), built on the shared dispatch core.

The service is described by a route in ``configs/llm.yaml`` (see :mod:`pcharness.llm.routes`): base URL, model, how
the key is found and sent, and the per-service request quirks (output-token parameter, ``reasoning_effort``, image
``detail``, extra headers and query parameters, transient HTTP 400 markers). Nothing here is keyed on a provider.
"""

from __future__ import annotations

import base64
import email.utils
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import httpx
from .base import AttemptOutcome, BaseLLM, PrepareError
from .budget import Budget
from .cache import RequestCache
from .routes import DEFAULT_CONFIG, REPO_ROOT, RouteSettings, load_route, resolve_route
from .secret import KeyFileError, Secret, resolve_key
from .types import GenConfig, ImagePart, Message, TextPart, is_cancelled

DEFAULT_LEDGER = "outputs/llm_ledger.jsonl"
NO_NETWORK_ENV = "PCH_LLM_NO_NETWORK"
"""If set to ``1``, an LLMClient without an injected transport refuses to send (tests set it)."""


def resolve_repo_path(p: str | Path) -> Path:
    """Relative paths resolve against the repository root (ledgers and caches stay inside the repo)."""
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else REPO_ROOT / p


def _retry_after_seconds(value: str | None, now: float) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(value)
        return max(0.0, dt.timestamp() - now)
    except (TypeError, ValueError, IndexError):
        return None


def is_transient_400(status: int, body: str, markers: tuple[str, ...] | list[str] = ()) -> bool:
    """True for an HTTP 400 whose body contains one of the route's ``transient_400_markers`` (e.g. a routing error
    code some gateways return briefly). No markers (the default): an HTTP 400 is never transient."""
    return status == 400 and any(m and m in (body or "") for m in markers)


#: HTTP statuses that are account states: waited out as ``out_of_credit`` in patient mode.
ACCOUNT_STATUSES = (401, 402, 403)
#: Body words that make any failed status an account state (``insufficient_quota``, "credit balance is too low", ...);
#: whole words only (letters around them break the match, so "load balancer" is not an account state).
_ACCOUNT_RE = re.compile(r"(?<![a-z])(quota|credits?|balance|billing|insufficient[ _-]?funds)(?![a-z])", re.I)


def is_account_state(status: int | None, body: str | None) -> bool:
    """True when a failed response means the account cannot pay or is not allowed right now: HTTP 401/402/403, or a
    body that mentions quota, credit, balance, billing or insufficient funds (error kind ``out_of_credit``; tokens are
    added on request, so patient mode probes every 30 min)."""
    return (status in ACCOUNT_STATUSES) or bool(_ACCOUNT_RE.search(body or ""))


def error_body(js: dict[str, Any]) -> str | None:
    """A short description when an HTTP 200 JSON body carries no completion: a non-null ``error`` member, or no
    (or an empty) ``choices`` list. None for a normal completion body (such a body is
    ``api_failure``, retried, never an invalid model reply)."""
    err = js.get("error")
    if err:
        if isinstance(err, dict):
            err = err.get("message") or err.get("code") or json.dumps(err)[:200]
        return f"error body: {str(err)[:300]}"
    ch = js.get("choices")
    if not isinstance(ch, list) or not ch or not isinstance(ch[0], dict):
        return "no choices in the response body"
    return None


def parse_completion(js: dict[str, Any]) -> AttemptOutcome:
    """Map a chat-completions JSON body to an outcome: ``refusal`` (refusal field or ``content_filter``),
    ``truncated`` (``finish_reason == "length"``), else ``success`` (even if the text is empty or malformed)."""
    choices = js.get("choices") or [{}]
    ch = choices[0] if isinstance(choices[0], dict) else {}
    msg = ch.get("message") or {}
    text = msg.get("content")
    if isinstance(text, list):  # some providers return content parts
        text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
    finish = ch.get("finish_reason")
    status = "success"
    if msg.get("refusal") or finish == "content_filter":
        status = "refusal"
        text = text or msg.get("refusal")
    elif finish == "length":
        status = "truncated"
    return AttemptOutcome("response", status=status, text=text, usage=_usage(js.get("usage")), finish_reason=finish,
                          model=js.get("model"))


def _usage(u: Any) -> dict[str, int]:
    if not isinstance(u, dict):
        return {}
    out = {k: int(v) for k, v in u.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    det = u.get("completion_tokens_details")
    if isinstance(det, dict) and isinstance(det.get("reasoning_tokens"), (int, float)):
        out["reasoning_tokens"] = int(det["reasoning_tokens"])
    return out


class LLMClient(BaseLLM):
    """The only path from repository code to a real API. See :class:`BaseLLM` for budget/ledger semantics.

    Construct with :meth:`from_config` (a route from ``configs/llm.yaml``). ``transport`` (e.g.
    ``httpx.MockTransport``) replaces the network for tests. The API key is resolved at every call
    (:func:`pcharness.llm.secret.resolve_key`: ``$api_key_env``, else ``api_key_file``, else ``$PCH_API_KEY_FILE``),
    held in a :class:`Secret`, and redacted from all diagnostics; it is never stored on the instance.
    """

    def __init__(self, *, base_url: str, model: str, route: str = "custom", api_key_env: str | None = None,
                 api_key_file: str | Path | None = None, api_key_required: bool = True,
                 auth_header: str = "Authorization", auth_scheme: str | None = "Bearer",
                 headers: dict[str, str] | None = None, query: dict[str, str] | None = None,
                 timeout_s: float = 600.0, connect_timeout_s: float = 30.0,
                 max_tokens_param: str = "max_completion_tokens", send_reasoning_effort: bool = True,
                 image_detail: str | None = None, route_max_concurrency: int | None = None,
                 transient_400_markers: tuple[str, ...] | list[str] = (),
                 transport: httpx.BaseTransport | None = None, **kw: Any) -> None:
        super().__init__(model=model, route=route, image_detail=image_detail, **kw)
        self.base_url = base_url.rstrip("/")
        self._key_env = api_key_env
        self._key_file = api_key_file
        self._key_required = api_key_required
        self.auth_header = auth_header
        self.auth_scheme = auth_scheme
        self.extra_headers = dict(headers or {})
        self.query = dict(query or {})
        self.timeout_s = timeout_s
        self.connect_timeout_s = connect_timeout_s
        self.max_tokens_param = max_tokens_param
        self.send_reasoning_effort = send_reasoning_effort
        self.route_max_concurrency = route_max_concurrency
        self.transient_400_markers = tuple(transient_400_markers)
        self._transport = transport

    @classmethod
    def from_config(cls, spec: str, budget: Budget | None = None,
                    ledger_path: str | Path | None = DEFAULT_LEDGER, cache: RequestCache | None = None, *,
                    config_path: str | Path | None = None, **kw: Any) -> "LLMClient":
        """Client for ``spec`` (``ROUTE`` or ``ROUTE:MODEL``) from the route config (``configs/llm.yaml``,
        ``$PCH_LLM_CONFIG`` or ``config_path``). ``budget`` defaults to the config's session/day limits with the
        per-run defaults of :class:`Budget`. ``ledger_path`` defaults to ``outputs/llm_ledger.jsonl`` (repo relative).
        Extra keywords override the route's settings or go to :class:`BaseLLM` (``transport``, ``api_key_file``,
        ``session_id``, ``max_attempts``, ``sleep``, ``clock``, ...). Raises :class:`pcharness.llm.routes.RouteError`
        (a ``ValueError``) for an unknown or unresolvable route."""
        r, bcfg = load_route(spec, config_path)
        params = resolve_route(spec.partition(":")[0], r).client_kwargs()
        params.update(kw)
        return cls(budget=budget or Budget.from_config(bcfg), ledger_path=ledger_path, cache=cache, **params)

    @property
    def settings(self) -> RouteSettings:
        """The route settings this client uses (no key value)."""
        return RouteSettings(name=self.route, base_url=self.base_url, model=self.model, auth_header=self.auth_header,
                             auth_scheme=self.auth_scheme, api_key_env=self._key_env,
                             api_key_file=None if self._key_file is None else str(self._key_file),
                             api_key_required=self._key_required, headers=dict(self.extra_headers),
                             query=dict(self.query), max_tokens_param=self.max_tokens_param,
                             send_reasoning_effort=self.send_reasoning_effort, image_detail=self.image_detail,
                             timeout_s=self.timeout_s, max_concurrency=self.route_max_concurrency,
                             transient_400_markers=self.transient_400_markers)

    # ------------------------------------------------------------------ hooks
    def _route_concurrency(self) -> int:
        return self.route_max_concurrency or 10**6

    def _prepare(self) -> Secret:
        if self._transport is None and os.environ.get(NO_NETWORK_ENV) == "1":
            raise PrepareError(f"network disabled ({NO_NETWORK_ENV}=1) and no transport injected")
        try:
            return resolve_key(api_key_env=self._key_env, api_key_file=self._key_file,
                               required=self._key_required, route=self.route)
        except KeyFileError as e:
            raise PrepareError(str(e)) from None

    def _redact(self, ctx: Any, text: str | None) -> str | None:
        return ctx.redact(text) if isinstance(ctx, Secret) else text

    def request_headers(self, key: Secret) -> dict[str, str]:
        """Headers for one request: the route's extra headers, then the authentication header (omitted when the key
        is empty, i.e. a keyless local route)."""
        h = {**self.extra_headers, "Content-Type": "application/json"}
        if key.reveal():
            h[self.auth_header] = f"{self.auth_scheme} {key.reveal()}" if self.auth_scheme else key.reveal()
        return h

    def endpoint(self) -> str:
        """The chat-completions URL (without the route's query parameters, which httpx adds)."""
        return f"{self.base_url}/chat/completions"

    def build_body(self, messages: list[Message], gen: GenConfig) -> dict[str, Any]:
        """OpenAI chat-completions body. Text-only messages get string content; others get parts, with images as
        base64 ``image_url`` data URLs carrying ``detail`` (image override, else the route's ``image_detail``; none
        when both are unset). The output-token limit uses the route's parameter name; ``reasoning_effort`` is sent
        only when the route allows it."""
        msgs = []
        for m in messages:
            parts = m.parts()
            if all(isinstance(p, TextPart) for p in parts):
                msgs.append({"role": m.role, "content": m.text() if not isinstance(m.content, str) else m.content})
                continue
            content = []
            for p in parts:
                if isinstance(p, TextPart):
                    content.append({"type": "text", "text": p.text})
                elif isinstance(p, ImagePart):
                    url: dict[str, Any] = {"url": f"data:{p.mime};base64,{base64.b64encode(p.data).decode()}"}
                    detail = p.detail or self.image_detail
                    if detail:
                        url["detail"] = detail
                    content.append({"type": "image_url", "image_url": url})
            msgs.append({"role": m.role, "content": content})
        params = gen.body_params(self.max_tokens_param)
        if not self.send_reasoning_effort and "reasoning_effort" not in gen.extra:
            params.pop("reasoning_effort", None)
        return {"model": self.model, "messages": msgs, **params}

    def _send(self, messages: list[Message], gen: GenConfig, ctx: Secret, cancel_token: Any,
              attempt: int) -> AttemptOutcome:
        body = self.build_body(messages, gen)
        client = httpx.Client(transport=self._transport,
                              timeout=httpx.Timeout(self.timeout_s, connect=self.connect_timeout_s))
        box: dict[str, Any] = {}
        done = threading.Event()

        def work() -> None:
            try:
                box["r"] = client.post(self.endpoint(), json=body, params=self.query or None,
                                       headers=self.request_headers(ctx))
            except BaseException as e:  # noqa: BLE001 - reported as an outcome
                box["e"] = e
            finally:
                done.set()

        th = threading.Thread(target=work, name="pch-llm-request", daemon=True)
        th.start()
        while not done.wait(0.05):
            if is_cancelled(cancel_token):
                client.close()  # aborts the in-flight request; whatever arrives later is discarded
                done.wait(2.0)
                return AttemptOutcome("cancelled", status="cancelled", error="cancelled in flight")
        client.close()
        if "e" in box:
            e = box["e"]
            if isinstance(e, httpx.TransportError):  # includes timeouts: charged, retried
                return AttemptOutcome("retryable", error=f"{type(e).__name__}: {e}", error_kind=type(e).__name__)
            return AttemptOutcome("fatal", error=f"{type(e).__name__}: {e}", error_kind=type(e).__name__)
        r: httpx.Response = box["r"]
        # account states keep their retry kind (bounded retries outside patient mode are unchanged) and get the
        # error kind out_of_credit, which a patient wait policy probes every 30 min
        account = r.status_code >= 400 and is_account_state(r.status_code, r.text)
        if r.status_code == 429 or 500 <= r.status_code <= 599:
            return AttemptOutcome("retryable", http_status=r.status_code, error=f"HTTP {r.status_code}: {r.text[:300]}",
                                  error_kind="out_of_credit" if account else f"http_{r.status_code}",
                                  retry_after_s=_retry_after_seconds(r.headers.get("retry-after"), time.time()))
        if r.status_code >= 400:
            if is_transient_400(r.status_code, r.text, self.transient_400_markers) and not account:
                return AttemptOutcome("retryable", http_status=r.status_code,
                                      error=f"HTTP {r.status_code}: {r.text[:300]}", error_kind="transient_400")
            return AttemptOutcome("fatal", http_status=r.status_code, error=f"HTTP {r.status_code}: {r.text[:500]}",
                                  error_kind="out_of_credit" if account else f"http_{r.status_code}")
        try:
            js = r.json()
        except ValueError:
            return AttemptOutcome("fatal", http_status=r.status_code, error=f"non-JSON body: {r.text[:300]}",
                                  error_kind="bad_json")
        if not isinstance(js, dict):
            return AttemptOutcome("fatal", http_status=r.status_code, error="unexpected JSON body",
                                  error_kind="bad_json")
        bad = error_body(js)
        if bad is not None:  # HTTP 200 without a completion: a transport failure, not a model reply
            return AttemptOutcome("retryable", http_status=r.status_code, error=f"HTTP {r.status_code}: {bad}",
                                  error_kind="out_of_credit" if is_account_state(None, bad) else "error_body")
        out = parse_completion(js)
        out.http_status = r.status_code
        return out

