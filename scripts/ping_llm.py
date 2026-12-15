#!/usr/bin/env python
"""Send one tiny request through a route to check its URL, model and API key (exactly 1 API call, no retries).

Usage:
    python scripts/ping_llm.py --llm openai:MODEL
    python scripts/ping_llm.py --llm vllm:MODEL --effort low

Prints the outcome, latency and token usage. The call is budget-guarded and recorded in the ledger
(``outputs/llm_ledger.jsonl`` unless ``--ledger``). Exit code 0 on success, 1 on any failure, 2 on a usage error.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pcharness.llm import Budget, GenConfig, LLMClient, Message  # noqa: E402
from pcharness.llm.client import DEFAULT_LEDGER  # noqa: E402


def main(argv: list[str] | None = None, **client_kw: Any) -> int:
    """CLI entry. ``client_kw`` go to :meth:`LLMClient.from_config` (tests inject ``transport``)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", "--route", dest="llm", required=True, metavar="ROUTE[:MODEL]",
                    help="route in configs/llm.yaml, optionally with a model override")
    ap.add_argument("--effort", default="low", help="reasoning_effort, if the route sends it (default low)")
    ap.add_argument("--max-tokens", type=int, default=256, help="output-token limit (default 256)")
    ap.add_argument("--ledger", default=DEFAULT_LEDGER)
    a = ap.parse_args(argv)
    try:
        client = LLMClient.from_config(a.llm, budget=Budget(max_requests_per_run=1, max_images_per_run=0),
                                       ledger_path=a.ledger, max_attempts=1, **client_kw)
        gen = GenConfig(reasoning_effort=a.effort, max_completion_tokens=a.max_tokens)
    except ValueError as e:   # includes RouteError (unknown route, missing model or base-URL variable)
        print(f"ping_llm: {e}", file=sys.stderr)
        return 2
    print(f"ping_llm: route {client.route}, model {client.model}, {client.endpoint()}", file=sys.stderr)
    r = client.complete([Message("user", "Reply with the single word OK.")], gen, purpose="ping",
                        run_id=f"ping-{time.strftime('%Y%m%d-%H%M%S')}")
    print(f"status={r.status} latency={r.latency_s:.2f}s model={r.model} reply={(r.text or '')[:80]!r} "
          f"usage={r.usage}" + (f" error={r.error}" if r.error else ""))
    return 0 if r.status == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
