"""Action batches: defaults, kept free of heavy imports so the CLI, the GUI and the eval
runners can read them at import time. The parser is :func:`pcharness.runtime.protocol.parse_reply`; execution is
``Engine.execute`` with ``Engine(max_batch=N)``."""

#: The engine constructor's default: one action per reply, today's behaviour byte for byte (programmatic callers and
#: ``pch manual`` are unchanged, like ``first_view``'s engine default).
ENGINE_MAX_BATCH = 1
#: The front ends' default (``pch run``/``chat``/``gui`` agent runs, and the eval runners).
FRONT_END_MAX_BATCH = 4
#: Largest ``max_batch`` accepted anywhere.
MAX_BATCH_LIMIT = 8
#: Images per observation answering a batch: None, no cap (every attachment of every action is
#: shown, identical render+variant pairs once). An int caps it for cost-controlled callers.
DEFAULT_MAX_BATCH_IMAGES: int | None = None
#: Prompt option flag (``@if opt:batch``) set by the agent loop when the engine's ``max_batch`` is above 1.
BATCH_OPTION = "batch"


def duplicate_of(envs: list) -> list:
    """For each envelope of one reply, the ``action_id`` of the first earlier envelope with the same tool and args
    (an exact duplicate, run once), else None."""
    from pcharness.contracts import canonical_json

    first: dict[str, str] = {}
    out: list = []
    for env in envs:
        key = canonical_json({"tool": env.tool, "args": env.args})
        out.append(first.get(key))
        first.setdefault(key, env.action_id)
    return out


def check_max_batch(n: object) -> int:
    """``n`` as an int in ``1..MAX_BATCH_LIMIT``; raises ValueError otherwise."""
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= MAX_BATCH_LIMIT:
        raise ValueError(f"max_batch must be an int in 1..{MAX_BATCH_LIMIT}, got {n!r}")
    return n


__all__ = ["BATCH_OPTION", "DEFAULT_MAX_BATCH_IMAGES", "ENGINE_MAX_BATCH", "FRONT_END_MAX_BATCH", "MAX_BATCH_LIMIT",
           "check_max_batch", "duplicate_of"]
