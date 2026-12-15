"""Make the evaluator package look deleted, for the removability checks (``tests/test_eval_removable.py``).

The evaluator (``pcharness.eval``: GT loaders, task building, scoring, benchmarks) is optional: the CLI and the GUI
must work without it. :func:`hidden_evaluator` hides it in this process the way a deleted folder would look:

- ``import pcharness.eval`` (or any submodule) raises ``ModuleNotFoundError``;
- ``importlib.util.find_spec("pcharness.eval")`` returns ``None`` (every finder on ``sys.meta_path`` is wrapped so it
  reports nothing for those names; a finder that *raised* instead would make ``find_spec`` raise, which a real
  deletion never does);
- already imported evaluator modules are taken out of ``sys.modules`` (and off the ``pcharness`` package) and put
  back on exit.

Child processes do not inherit this; a check that hides the evaluator must also make sure nothing starts one that
needs it (see the test). Setting ``PCH_HIDE_EVAL=1`` makes ``tests/conftest.py`` hide it for a whole pytest session,
so the core suite can be run as if the folder were gone (``PCH_HIDE_EVAL=1 pytest -q tests``).
"""

from __future__ import annotations

import contextlib
import importlib
import sys
from typing import Any, Iterator

#: The package that is hidden.
EVAL_PACKAGE = "pcharness.eval"


def is_hidden_name(name: str) -> bool:
    """Whether ``name`` is the evaluator package or one of its submodules."""
    return name == EVAL_PACKAGE or name.startswith(EVAL_PACKAGE + ".")


class _Filtered:
    """A ``sys.meta_path`` finder that reports nothing for the evaluator and delegates everything else."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def find_spec(self, name: str, path: Any = None, target: Any = None) -> Any:
        if is_hidden_name(name):
            return None
        fs = getattr(self._inner, "find_spec", None)
        return fs(name, path, target) if fs is not None else None

    def invalidate_caches(self) -> None:
        ic = getattr(self._inner, "invalidate_caches", None)
        if ic is not None:
            ic()

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._inner, attr)


def hide() -> dict[str, Any]:
    """Hide the evaluator until :func:`restore` is called with the returned state."""
    saved_mods = {n: m for n, m in sys.modules.items() if is_hidden_name(n)}
    for n in saved_mods:
        del sys.modules[n]
    pkg = sys.modules.get("pcharness")
    attr = EVAL_PACKAGE.rsplit(".", 1)[1]
    saved_attr = pkg.__dict__.pop(attr, None) if pkg is not None else None
    added = [_Filtered(f) for f in sys.meta_path if not isinstance(f, _Filtered)]
    it = iter(added)
    sys.meta_path[:] = [f if isinstance(f, _Filtered) else next(it) for f in sys.meta_path]
    importlib.invalidate_caches()
    return {"mods": saved_mods, "attr": saved_attr, "added": added}


def restore(state: dict[str, Any]) -> None:
    """Undo :func:`hide` (nested hiding is undone one level at a time). Finders added to ``sys.meta_path`` in the
    meantime (e.g. by a library imported while the evaluator was hidden) are kept."""
    ours = {id(f) for f in state["added"]}
    sys.meta_path[:] = [f._inner if id(f) in ours else f for f in sys.meta_path]
    for n in [n for n in sys.modules if is_hidden_name(n)]:
        del sys.modules[n]
    sys.modules.update(state["mods"])
    pkg = sys.modules.get("pcharness")
    if pkg is not None and state["attr"] is not None:
        setattr(pkg, EVAL_PACKAGE.rsplit(".", 1)[1], state["attr"])
    importlib.invalidate_caches()


@contextlib.contextmanager
def hidden_evaluator() -> Iterator[None]:
    """Context manager: the evaluator package looks deleted inside the block."""
    state = hide()
    try:
        yield
    finally:
        restore(state)


__all__ = ["EVAL_PACKAGE", "hidden_evaluator", "hide", "is_hidden_name", "restore"]
