"""API-key handling. The key is read at call time, held in a :class:`Secret` whose repr hides it, and redacted from
every diagnostic string. It is never logged, cached, hashed or written to the ledger.

Where the key comes from (see :func:`resolve_key`): the route's environment variable (``OPENAI_API_KEY``, ...), else
a key file (the route's ``api_key_file``, else ``$PCH_API_KEY_FILE``). There is no default key location.
"""

from __future__ import annotations

import os
from pathlib import Path

REDACTED = "[REDACTED]"


class Secret:
    """Opaque holder for the API key. ``str``/``repr`` never show it; :meth:`reveal` is used only for the header."""

    __slots__ = ("_v",)

    def __init__(self, value: str) -> None:
        self._v = value

    def reveal(self) -> str:
        """The raw key. Call only to build the authentication header."""
        return self._v

    def redact(self, text: str | None) -> str | None:
        """``text`` with every occurrence of the key replaced by ``[REDACTED]``."""
        if text is None or not self._v:
            return text
        return text.replace(self._v, REDACTED)

    def __repr__(self) -> str:
        return "Secret(<redacted>)"

    __str__ = __repr__

    def __reduce__(self):  # never pickle the key
        raise TypeError("Secret cannot be pickled")


class KeyFileError(RuntimeError):
    """No usable API key: the key variable and key file are unset, or the key file is missing, unreadable or empty.
    The message names the variable or the path, never the content."""


KEY_FILE_ENV = "PCH_API_KEY_FILE"


def key_file_path(env_var: str = KEY_FILE_ENV, override: str | Path | None = None) -> Path | None:
    """The key-file path: explicit ``override``, else ``$env_var`` (``~`` expanded), else None (no default)."""
    raw = str(override) if override is not None else os.environ.get(env_var)
    return Path(os.path.expanduser(raw)) if raw else None


def read_key(path: Path) -> Secret:
    """Read and strip the key file into a :class:`Secret`. Raises :class:`KeyFileError` (path only) on failure."""
    try:
        value = path.read_text(encoding="utf-8").strip()
    except OSError as e:
        raise KeyFileError(f"cannot read API key file {path}: {type(e).__name__}") from None
    if not value:
        raise KeyFileError(f"API key file {path} is empty")
    return Secret(value)


def resolve_key(*, api_key_env: str | None = None, api_key_file: str | Path | None = None, required: bool = True,
                route: str = "route", file_env: str = KEY_FILE_ENV) -> Secret:
    """The API key for one call, read now (never cached).

    Order: ``$api_key_env`` if set and non-empty; else the file ``api_key_file``; else, for a ``required`` route only,
    the file ``$file_env`` (``PCH_API_KEY_FILE``; a keyless local route never picks up that shared file, so a cloud
    key is not sent to a local server by accident). With none of them, a ``required`` route raises
    :class:`KeyFileError` naming the variables to set; an optional route returns an empty :class:`Secret` (no
    authentication header is sent).
    """
    if api_key_env:
        value = (os.environ.get(api_key_env) or "").strip()
        if value:
            return Secret(value)
    if api_key_file:
        return read_key(Path(os.path.expanduser(str(api_key_file))))
    path = key_file_path(file_env) if required else None
    if path is not None:
        return read_key(path)
    if not required:
        return Secret("")
    where = f"set {api_key_env} or {file_env}" if api_key_env else f"set {file_env} (or api_key_env for the route)"
    raise KeyFileError(f"no API key for route {route!r}: {where}")
