"""Request/response types of ``pcharness.llm``: messages, generation config, responses, cancel tokens.

These are the only types needs to build a request and read a reply.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Union

REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
"""Accepted ``reasoning_effort`` values (the OpenAI chat-completions set). Which ones a model honours depends on the
service; routes that do not take the parameter set ``send_reasoning_effort: false`` and it is not sent."""

STATUSES = ("success", "truncated", "refusal", "api_failure", "budget_exhausted", "cancelled")
"""Closed set of :attr:`LLMResponse.status` values."""

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class TextPart:
    """A text content part."""

    text: str


@dataclass(frozen=True)
class ImagePart:
    """An image content part: encoded image bytes (PNG/JPEG) sent verbatim as a base64 data URL.

    ``detail`` overrides the route's ``image_detail`` for this image (None = route default). Images are never resized
    here. ``sha256`` of the bytes enters the request hash and the per-run image accounting.
    """

    data: bytes = field(repr=False)
    mime: str = "image/png"
    detail: str | None = None

    @classmethod
    def from_path(cls, path: str | Path, detail: str | None = None) -> "ImagePart":
        """Read an image file. The MIME type follows the extension (``.jpg``/``.jpeg`` -> JPEG, else PNG)."""
        p = Path(path)
        mime = "image/jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        return cls(p.read_bytes(), mime, detail)

    @property
    def sha256(self) -> str:
        """Hex sha256 of the image bytes."""
        return hashlib.sha256(self.data).hexdigest()


Part = Union[TextPart, ImagePart]


@dataclass(frozen=True)
class Message:
    """One chat message. ``content`` is a plain string or an ordered list of parts (text and images)."""

    role: Role
    content: str | list[Part] | tuple[Part, ...]

    def parts(self) -> list[Part]:
        """Content as a list of parts (a string becomes one :class:`TextPart`)."""
        if isinstance(self.content, str):
            return [TextPart(self.content)]
        return list(self.content)

    def images(self) -> list[ImagePart]:
        """The image parts of this message, in order."""
        return [p for p in self.parts() if isinstance(p, ImagePart)]

    def text(self) -> str:
        """All text parts joined by blank lines (images omitted)."""
        return "\n\n".join(p.text for p in self.parts() if isinstance(p, TextPart))


@dataclass(frozen=True)
class GenConfig:
    """Generation parameters. ``max_completion_tokens`` is the output-token limit (reasoning plus visible output on
    reasoning models); it is sent under the route's parameter name (``max_completion_tokens`` or ``max_tokens``).

    ``extra`` is merged into the request body as-is (keys must be JSON-serialisable); it enters the request hash.
    """

    reasoning_effort: str = "medium"
    max_completion_tokens: int | None = 8192
    temperature: float | None = None
    seed: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"reasoning_effort must be one of {REASONING_EFFORTS}, got {self.reasoning_effort!r}")
        if self.max_completion_tokens is not None and self.max_completion_tokens <= 0:
            raise ValueError("max_completion_tokens must be positive")

    def body_params(self, max_tokens_param: str = "max_completion_tokens") -> dict[str, Any]:
        """Parameters as they appear in the chat-completions body (None values omitted)."""
        out: dict[str, Any] = {"reasoning_effort": self.reasoning_effort}
        if self.max_completion_tokens is not None:
            out[max_tokens_param] = self.max_completion_tokens
        if self.temperature is not None:
            out["temperature"] = self.temperature
        if self.seed is not None:
            out["seed"] = self.seed
        out.update(self.extra)
        return out


@dataclass(frozen=True)
class LLMResponse:
    """Result of one :meth:`complete` call (possibly several attempts).

    - ``status``: one of :data:`STATUSES`. ``budget_exhausted`` means nothing (more) was sent.
    - ``text``: the model's visible answer (None unless success/truncated/refusal).
    - ``usage``: token counts reported by the provider (prompt/completion/total, reasoning if reported), summed over
      attempts that returned a body. Empty if unknown.
    - ``latency_s``: wall seconds for the whole call, retries and backoff included.
    - ``attempts``: number of attempts *sent* (each one is charged, except the ``infra_attempts`` below); 0 for cache
      hits and refusals before sending.
    - ``request_hash``: sha256 of the canonical request (model, messages with image hashes, generation params).
    - ``error``: short diagnostic, redacted (never contains the API key).
    - ``infra_attempts``: attempts among ``attempts`` that brought no completion and were refunded (patient mode only);
      ``wait_s``: seconds this call spent waiting out outages (patient mode).
    """

    status: str
    text: str | None
    usage: dict[str, int]
    latency_s: float
    attempts: int
    request_hash: str
    finish_reason: str | None = None
    cached: bool = False
    error: str | None = None
    model: str | None = None
    images: int = 0
    infra_attempts: int = 0
    wait_s: float = 0.0

    def to_event_payload(self) -> dict[str, Any]:
        """JSON payload for an ``llm_response`` event (proposed contract; replayed by ScriptedReplayLLM). The patient
        mode counters ``infra_attempts`` / ``wait_s`` are included only when non-zero."""
        out = {"status": self.status, "text": self.text, "usage": dict(self.usage), "latency_s": self.latency_s,
               "attempts": self.attempts, "request_hash": self.request_hash, "finish_reason": self.finish_reason,
               "cached": self.cached, "error": self.error, "model": self.model, "images": self.images}
        if self.infra_attempts or self.wait_s:
            out.update(infra_attempts=self.infra_attempts, wait_s=round(self.wait_s, 3))
        return out


class CancelToken:
    """Thread-safe cancel flag. ``cancel()`` aborts an in-flight request; its late response is discarded.

    :meth:`LLMClient.complete` also accepts a ``threading.Event`` or any object with a boolean ``is_cancelled``.
    """

    def __init__(self) -> None:
        self._ev = threading.Event()

    def cancel(self) -> None:
        """Request cancellation (idempotent)."""
        self._ev.set()

    @property
    def is_cancelled(self) -> bool:
        """True once :meth:`cancel` was called."""
        return self._ev.is_set()

    def wait(self, timeout: float | None) -> bool:
        """Block up to ``timeout`` seconds; True if cancelled."""
        return self._ev.wait(timeout)


def is_cancelled(token: Any) -> bool:
    """Duck-typed check for :class:`CancelToken`, ``threading.Event`` or objects with ``is_cancelled``."""
    if token is None:
        return False
    if isinstance(token, threading.Event):
        return token.is_set()
    v = getattr(token, "is_cancelled", False)
    return bool(v() if callable(v) else v)


def wait_or_cancel(token: Any, seconds: float, sleep_step: float = 0.05) -> bool:
    """Sleep ``seconds`` but return early (True) if ``token`` is cancelled."""
    import time

    if seconds <= 0:
        return is_cancelled(token)
    if isinstance(token, (CancelToken, threading.Event)):
        return token.wait(seconds)
    end = time.monotonic() + seconds
    while True:
        if is_cancelled(token):
            return True
        left = end - time.monotonic()
        if left <= 0:
            return False
        time.sleep(min(sleep_step, left))


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def hashable_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Messages with images replaced by ``{"image_sha256", "mime", "detail"}`` (no bytes, no secrets)."""
    out = []
    for m in messages:
        parts = []
        for p in m.parts():
            if isinstance(p, TextPart):
                parts.append({"type": "text", "text": p.text})
            elif isinstance(p, ImagePart):
                parts.append({"type": "image", "image_sha256": p.sha256, "mime": p.mime, "detail": p.detail})
            else:
                raise TypeError(f"unsupported content part {type(p).__name__}")
        out.append({"role": m.role, "content": parts})
    return out


def request_hash(model: str, messages: list[Message], gen: GenConfig, image_detail: str | None = None) -> str:
    """sha256 over the canonical request: model, messages (image bytes by hash), generation params, image detail.

    The API key, base URL and headers never enter the hash, so cache keys cannot leak credentials.
    """
    material = {"model": model, "messages": hashable_messages(messages), "gen": gen.body_params(),
                "image_detail": image_detail}
    return hashlib.sha256(_canonical(material).encode()).hexdigest()
