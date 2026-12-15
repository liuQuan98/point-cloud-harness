"""Live smoke test of one route: at most 3 API calls (text, one image, one deliberately cancelled call).

**Makes real calls only with ``--yes``**; without it, it prints the plan and exits. Every attempt is
recorded in the ledger (default ``outputs/llm_ledger.jsonl``) under run id ``smoke-<time>``; retries are disabled
(``max_attempts=1``) and the run budget is exactly the number of planned calls, so the call count cannot exceed it.

    python -m pcharness.llm.smoke --llm openai:MODEL --yes                  # 3 calls
    python -m pcharness.llm.smoke --llm vllm:MODEL --yes --only text        # 1 call
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import threading
import time
from typing import Any

from .budget import Budget
from .client import DEFAULT_LEDGER, LLMClient
from .types import CancelToken, GenConfig, ImagePart, LLMResponse, Message, TextPart

CHECKS = ("text", "image", "cancel")


def smoke_image_png(width: int = 640, height: int = 478) -> bytes:
    """A 640x478 PNG: grey background with a solid red square in the centre (expected answer: red)."""
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (width, height), (128, 128, 128))
    ImageDraw.Draw(im).rectangle([width // 2 - 80, height // 2 - 80, width // 2 + 80, height // 2 + 80],
                                 fill=(220, 20, 20))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def run_check(client: LLMClient, check: str, run_id: str, cancel_after_s: float = 1.5) -> LLMResponse:
    """Run one smoke check (exactly one attempt, since the client uses ``max_attempts=1``)."""
    gen = GenConfig(reasoning_effort="low", max_completion_tokens=256)
    if check == "text":
        msgs = [Message("user", "Reply with the single word OK.")]
        return client.complete(msgs, gen, purpose="smoke_text", run_id=run_id)
    if check == "image":
        msgs = [Message("user", [TextPart("What colour is the square in the centre? Answer with one word."),
                                 ImagePart(smoke_image_png())])]
        return client.complete(msgs, gen, purpose="smoke_image", run_id=run_id)
    if check == "cancel":
        tok = CancelToken()
        threading.Timer(cancel_after_s, tok.cancel).start()
        msgs = [Message("user", "Count from 1 to 200, one number per line.")]
        return client.complete(msgs, GenConfig(reasoning_effort="low", max_completion_tokens=2048),
                               purpose="smoke_cancel", run_id=run_id, cancel_token=tok)
    raise ValueError(f"unknown check {check!r}")


def expected_status(check: str) -> tuple[str, ...]:
    """Statuses that count as a pass for each check."""
    return ("cancelled",) if check == "cancel" else ("success",)


def main(argv: list[str] | None = None) -> int:
    """CLI entry. Returns 0 if every check passed, 1 otherwise, 2 if not confirmed with ``--yes``."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yes", action="store_true", help="actually make the live calls")
    ap.add_argument("--only", choices=CHECKS, action="append", help="run only these checks (repeatable)")
    ap.add_argument("--llm", "--route", dest="llm", required=True, metavar="ROUTE[:MODEL]",
                    help="route in configs/llm.yaml, optionally with a model override")
    ap.add_argument("--ledger", default=DEFAULT_LEDGER)
    ap.add_argument("--cancel-after", type=float, default=1.5, help="seconds before the cancel check cancels")
    a = ap.parse_args(argv)
    checks = tuple(a.only) if a.only else CHECKS
    if not a.yes:
        print(f"Plan: {len(checks)} live call(s) on {a.llm}: {', '.join(checks)}. Ledger: {a.ledger}. "
              "Re-run with --yes to send.")
        return 2
    run_id = f"smoke-{time.strftime('%Y%m%d-%H%M%S')}"
    budget = Budget(max_requests_per_run=len(checks), max_images_per_run=1, max_wall_s_per_run=900.0)
    client = LLMClient.from_config(a.llm, budget=budget, ledger_path=a.ledger, cache=None, max_attempts=1)
    ok = True
    for c in checks:
        r = run_check(client, c, run_id, a.cancel_after)
        passed = r.status in expected_status(c)
        ok &= passed
        print(json.dumps({"check": c, "pass": passed, "status": r.status, "attempts": r.attempts,
                          "latency_s": r.latency_s, "usage": r.usage, "finish_reason": r.finish_reason,
                          "text": (r.text or "")[:80], "error": r.error}, ensure_ascii=False))
    print(f"--- ledger lines for run {run_id}:")
    for rec in client.ledger.records():
        if rec.get("run_id") == run_id:
            print(json.dumps(rec, sort_keys=True))
    st = client.budget_status(run_id)
    print(f"--- attempts charged in this run: {st.attempts_used}; day left: {st.day_left}")
    return 0 if ok else 1


def _cli(argv: Any = None) -> None:
    sys.exit(main(argv))


if __name__ == "__main__":
    _cli()
