"""LLM route presets: parsing ``--llm`` specs, loading ``configs/llm.yaml`` and resolving one route.

A *route* is a named entry in ``configs/llm.yaml`` describing one OpenAI-compatible chat-completions service: its
base URL, default model, how the API key is found and sent, and the request quirks of that service (output-token
parameter name, whether ``reasoning_effort`` is sent, image ``detail``, extra headers and query parameters). Nothing
in the code is keyed on a provider name; every difference lives in the config.

``--llm`` spec grammar (the same everywhere: ``pch run/chat/gui``, the eval runners, ``scripts/ping_llm.py``):

- ``mock:FILE`` / ``replay:RUN_DIR``: offline backends (``mock`` and ``replay`` are reserved prefixes);
- ``ROUTE``: a route with its configured default model;
- ``ROUTE:MODEL``: a route with a model override. Only the first ``:`` separates, so model names may contain ``:``,
  ``/`` and ``.`` (``ollama:qwen2.5vl:7b``, ``openrouter:vendor/model-name``).

String values in a route may reference environment variables as ``${VAR}`` or ``${VAR:-default}``; ``{model}`` in
``base_url`` is replaced by the resolved model (deployment-style URLs). A missing variable without a default is a
:class:`RouteError` that names the variable.

The config file is ``configs/llm.yaml`` unless ``$PCH_LLM_CONFIG`` names another file.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "llm.yaml"
CONFIG_ENV = "PCH_LLM_CONFIG"
"""Environment variable naming an alternative route config file."""
KEY_FILE_ENV = "PCH_API_KEY_FILE"
"""Environment variable naming a file that holds the API key (used when the route's key variable is unset)."""
RESERVED_PREFIXES = ("mock", "replay")
"""``--llm`` prefixes that select offline backends; no route may use these names."""
NON_ROUTE_KEYS = frozenset({"budget"})
"""Top-level config keys that are not routes."""

_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class RouteError(ValueError):
    """A malformed ``--llm`` spec, an unknown route, or a route that cannot be resolved (missing model, base URL or
    environment variable). Messages name variables and routes, never key values."""


@dataclass(frozen=True)
class LLMSpec:
    """A parsed ``--llm`` value. ``kind`` is ``mock``, ``replay`` or ``route``; ``arg`` is the file or run dir of an
    offline spec; ``route``/``model`` are set for a route spec (``model`` None = the route's default)."""

    kind: str
    raw: str
    route: str | None = None
    model: str | None = None
    arg: str | None = None

    @property
    def live(self) -> bool:
        """True for a route (network) spec."""
        return self.kind == "route"


def parse_llm_spec(spec: str) -> LLMSpec:
    """Parse an ``--llm`` value (module docstring). Raises :class:`RouteError` for an empty spec, an empty route or
    model name, or an offline spec without its argument."""
    if spec is None or not str(spec).strip():
        raise RouteError(no_llm_message())
    spec = str(spec).strip()
    head, sep, tail = spec.partition(":")
    if head in RESERVED_PREFIXES:
        if not tail:
            raise RouteError("mock:FILE needs a file" if head == "mock" else "replay:RUN_DIR needs a run directory")
        return LLMSpec(kind=head, raw=spec, arg=tail)
    if not head:
        raise RouteError(f"--llm {spec!r}: missing route name before ':'")
    if sep and not tail:
        raise RouteError(f"--llm {spec!r}: missing model name after ':' (use {head} or {head}:MODEL)")
    return LLMSpec(kind="route", raw=spec, route=head, model=tail or None)


def is_live_spec(spec: str) -> bool:
    """True for a route spec (anything that is not ``mock:``/``replay:``); no validation."""
    head = str(spec).partition(":")[0]
    return head not in RESERVED_PREFIXES


def config_path(path: str | Path | None = None) -> Path:
    """The route config file: ``path``, else ``$PCH_LLM_CONFIG``, else ``configs/llm.yaml``."""
    raw = path if path is not None else (os.environ.get(CONFIG_ENV) or DEFAULT_CONFIG)
    return Path(os.path.expanduser(str(raw)))


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """The parsed route config (an empty dict for an empty file)."""
    p = config_path(path)
    cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict):
        raise RouteError(f"{p}: expected a mapping of routes")
    bad = sorted(k for k in cfg if k in RESERVED_PREFIXES or ":" in str(k))
    if bad:
        raise RouteError(f"{p}: route names may not be {RESERVED_PREFIXES} or contain ':' ({bad})")
    return cfg


def route_names(cfg: dict[str, Any] | None = None) -> list[str]:
    """Route names defined in ``cfg`` (default: the loaded config), in file order."""
    cfg = load_config() if cfg is None else cfg
    return [k for k, v in cfg.items() if k not in NON_ROUTE_KEYS and isinstance(v, dict)]


def presets_text(cfg: dict[str, Any] | None = None) -> str:
    """``openai, azure, ...`` (the routes defined in the config), or a note when the config cannot be read."""
    try:
        names = route_names(cfg)
    except (OSError, RouteError, yaml.YAMLError) as e:
        return f"(cannot read the route config: {type(e).__name__})"
    return ", ".join(names) if names else "(none defined)"


def no_llm_message(cfg: dict[str, Any] | None = None) -> str:
    """The error for a missing ``--llm``: there is no live default, so the user must pick a route."""
    return ("no model selected: pass --llm ROUTE[:MODEL] (routes in configs/llm.yaml: "
            f"{presets_text(cfg)}), or --llm mock:FILE / replay:RUN_DIR for offline runs")


def load_route(spec: str, config_path: str | Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(route_cfg, budget_cfg)`` for ``spec`` (``ROUTE`` or ``ROUTE:MODEL``) from the route config. The returned
    route dict is a copy with the ``model`` override applied; environment references are not expanded (see
    :func:`resolve_route`). Raises :class:`RouteError` (a ``ValueError``) for a bad spec or an unknown route."""
    s = parse_llm_spec(spec)
    if not s.live:
        raise RouteError(f"--llm {spec!r} is an offline spec, not a route")
    cfg = load_config(config_path)
    names = route_names(cfg)
    if s.route not in names:
        raise RouteError(f"unknown route {s.route!r}; routes in {_config_label(config_path)}: "
                         f"{', '.join(names) or '(none)'}")
    r = dict(cfg[s.route])
    if s.model is not None:
        r["model"] = s.model
    return r, dict(cfg.get("budget") or {})


def _config_label(path: str | Path | None) -> str:
    p = config_path(path)
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def expand_env(value: Any, what: str, route: str) -> Any:
    """``value`` with ``${VAR}`` / ``${VAR:-default}`` replaced from the environment (non-strings unchanged).
    Raises :class:`RouteError` naming ``VAR`` when it is unset or empty and has no default."""
    if not isinstance(value, str):
        return value

    def sub(m: re.Match) -> str:
        name, default = m.group(1), m.group(2)
        v = os.environ.get(name)
        if v:
            return v
        if default is not None:
            return default
        raise RouteError(f"route {route!r}: {what} needs the environment variable {name}")

    return _ENV_REF.sub(sub, value)


@dataclass(frozen=True)
class RouteSettings:
    """One resolved route: everything :class:`pcharness.llm.LLMClient` needs except the key value itself.

    - ``auth_header`` / ``auth_scheme``: the key is sent as ``<auth_header>: <auth_scheme> <key>`` (no scheme:
      the bare key, e.g. ``api-key: <key>``).
    - ``api_key_env``: variable holding the key; ``api_key_file``: optional per-route key file. When the variable is
      unset, the key file is the route's ``api_key_file``, else ``$PCH_API_KEY_FILE``.
    - ``api_key_required``: False for local servers that run without authentication (the header is then omitted
      when no key is found).
    - ``max_tokens_param``: body name of the output-token limit (``max_completion_tokens`` or ``max_tokens``).
    - ``send_reasoning_effort``: whether ``reasoning_effort`` goes into the request body.
    - ``transient_400_markers``: substrings of an HTTP 400 body that mark a transient routing error (retried).
    - ``max_concurrency``: per-route cap on in-flight requests (None: only the global budget cap applies).
    """

    name: str
    base_url: str
    model: str
    auth_header: str = "Authorization"
    auth_scheme: str | None = "Bearer"
    api_key_env: str | None = None
    api_key_file: str | None = None
    api_key_required: bool = True
    headers: dict[str, str] = field(default_factory=dict)
    query: dict[str, str] = field(default_factory=dict)
    max_tokens_param: str = "max_completion_tokens"
    send_reasoning_effort: bool = True
    image_detail: str | None = None
    timeout_s: float = 600.0
    max_concurrency: int | None = None
    transient_400_markers: tuple[str, ...] = ()

    def client_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for :class:`pcharness.llm.LLMClient`."""
        return dict(base_url=self.base_url, model=self.model, route=self.name, auth_header=self.auth_header,
                    auth_scheme=self.auth_scheme, api_key_env=self.api_key_env, api_key_file=self.api_key_file,
                    api_key_required=self.api_key_required, headers=dict(self.headers), query=dict(self.query),
                    max_tokens_param=self.max_tokens_param, send_reasoning_effort=self.send_reasoning_effort,
                    image_detail=self.image_detail, timeout_s=self.timeout_s,
                    route_max_concurrency=self.max_concurrency, transient_400_markers=self.transient_400_markers)


_ROUTE_KEYS = frozenset({"base_url", "model", "auth_header", "auth_scheme", "api_key_env", "api_key_file",
                         "api_key_required", "headers", "query", "max_output_tokens_param", "send_reasoning_effort",
                         "image_detail", "timeout_s", "max_concurrency", "transient_400_markers", "notes"})


def _as_bool(value: Any, what: str, route: str) -> bool:
    if isinstance(value, bool):
        return value
    v = str(value).strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off", ""):
        return False
    raise RouteError(f"route {route!r}: {what} must be true or false (got {value!r})")


def resolve_route(name: str, r: dict[str, Any]) -> RouteSettings:
    """Resolve a route dict (from :func:`load_route`) into :class:`RouteSettings`: environment references expanded in
    every string value, ``{model}`` substituted into ``base_url``, types checked (booleans and numbers may come from
    environment variables as strings). Raises :class:`RouteError` with a message naming what is missing (never a key
    value)."""
    unknown = sorted(set(r) - _ROUTE_KEYS)
    if unknown:
        raise RouteError(f"route {name!r}: unknown keys {unknown} (allowed: {sorted(_ROUTE_KEYS)})")

    def get(key: str, default: Any = None) -> Any:   # an explicit null stays null (e.g. auth_scheme: null)
        return expand_env(r[key], key, name) if key in r else default

    model = get("model")
    if not model:
        raise RouteError(f"route {name!r} has no default model: use --llm {name}:MODEL or set 'model' for this "
                         f"route in the route config")
    model = str(model)
    base_url = get("base_url")
    if not base_url:
        raise RouteError(f"route {name!r} has no base_url")
    base_url = re.sub(r"(?<!:)//+", "/", str(base_url).replace("{model}", model)).rstrip("/")  # "${ENDPOINT}/x"
    if not re.match(r"^https?://", base_url):
        raise RouteError(f"route {name!r}: base_url must start with http:// or https:// (got {base_url!r})")
    headers = {str(k): str(expand_env(v, f"header {k}", name)) for k, v in (r.get("headers") or {}).items()}
    query = {str(k): str(expand_env(v, f"query parameter {k}", name)) for k, v in (r.get("query") or {}).items()}
    markers = r.get("transient_400_markers") or ()
    if isinstance(markers, str):
        markers = (markers,)
    try:
        conc = int(get("max_concurrency") or 0) or None
        timeout = float(get("timeout_s", 600))
    except (TypeError, ValueError) as e:
        raise RouteError(f"route {name!r}: max_concurrency / timeout_s must be numbers ({e})") from None
    scheme = get("auth_scheme", "Bearer")
    tokens_param = str(get("max_output_tokens_param") or "max_completion_tokens")
    if tokens_param not in ("max_completion_tokens", "max_tokens"):
        raise RouteError(f"route {name!r}: max_output_tokens_param must be max_completion_tokens or max_tokens")
    key_file = get("api_key_file")
    return RouteSettings(
        name=name, base_url=base_url, model=model, auth_header=str(get("auth_header") or "Authorization"),
        auth_scheme=str(scheme) if scheme else None, api_key_env=get("api_key_env") or None,
        api_key_file=str(key_file) if key_file else None,
        api_key_required=_as_bool(get("api_key_required", True), "api_key_required", name),
        headers=headers, query=query, max_tokens_param=tokens_param,
        send_reasoning_effort=_as_bool(get("send_reasoning_effort", True), "send_reasoning_effort", name),
        image_detail=get("image_detail") or None, timeout_s=timeout, max_concurrency=conc,
        transient_400_markers=tuple(str(m) for m in markers))


__all__ = ["CONFIG_ENV", "DEFAULT_CONFIG", "KEY_FILE_ENV", "LLMSpec", "RESERVED_PREFIXES", "RouteError",
           "RouteSettings", "config_path", "expand_env", "is_live_spec", "load_config", "load_route",
           "no_llm_message", "parse_llm_spec", "presets_text", "resolve_route", "route_names"]
