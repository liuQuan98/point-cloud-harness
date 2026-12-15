"""MSQA GPT-score judge over any OpenAI-compatible chat endpoint. Eval only.

MSQA (Linghu et al., "Multi-modal Situated Reasoning in 3D Scenes", arXiv 2409.02389; code github.com/MSR3D/MSR3D,
``evaluator/evaluate_msqa.py``) scores open-ended answers with an LLM judge: the prompt of the paper's Appendix B.1.1
(Figure 17) as the system message, then one user message ``"Question: ...\\nAnswer: ...\\nGround Truth: ..."``; the
first integer in the reply is the score ``s`` (1-5) and the item's GPT-score is ``(s - 1) * 25`` (reported here as
the fraction ``(s - 1) / 4``). :data:`MSQA_JUDGE_PROMPT` is Figure 17 verbatim; the question is the item's
``judge_question`` (situation and question) and the ground truth its first reference answer.

The judge model is the user's choice. The default is a local server, e.g. vLLM with gpt-oss-20b::

    vllm serve openai/gpt-oss-20b --port 8011        # then --judge-base-url http://127.0.0.1:8011/v1

Differences from MSQA's script, for reproducibility: temperature 0 by default (MSQA uses the API default), one
request at a time by default (with a local vLLM server, concurrent requests are batched and the batch changes the
numerics: about 6% of the scores changed between two batched runs, none between two sequential runs), and a reply
without an integer is retried once and then left unscored (MSQA's script would stop with an error); the grader counts
unscored items as score 1 and reports how many there were.

Safety: endpoints other than localhost are refused unless ``allow_remote`` is set (CLI ``--judge-allow-remote``);
``max_calls`` is a hard cap on requests per run; the API key, if any, is read from the environment variable the
user names (``key_env``) and never stored. Scores are cached in a JSONL file keyed by the judge model, the prompt
and the item's (question, answer, ground truth), so a re-run only sends new or changed items.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

MSQA_JUDGE_PROMPT = """Score open-ended answers from 1 to 5 based on accuracy, completeness, and relevance to the ground truth.
Criteria:
Counting:
Question: How many tables are in the room?
Ground Truth: Three
Example Response: Two
Score: 1 (Significant discrepancy)
Existence:
Question: Is there a chair on my left?
Ground Truth: Yes
Example Response: Yes, there is a chair on the left.
Score: 5 (Correct match)
Description:
Question: Describe the <couch-3-IMG> on my left.
Ground Truth: Black couch with yellow and orange pillows.
Example Response: Multicolored bed.
Score: 1 (Incorrect identification)
Spatial Relationship:
Question: What is the relationship between the desk and the computer tower?
Ground Truth: Inside the desk.
Example Response: To the right of the desk.
Score: 1 (Incorrect relationship)
Question: What is the relationship between the chair and the table?
Ground Truth: On the left of the table.
Example Response: On the left of the table.
Score: 5 (Correct match)
Navigation:
Question: How do I reach the window on my right from my current position?
Ground Truth: Turn right and walk to the middle distance.
Example Response: Turn to your right.
Score: 3 (Partial instructions)
Question: Where is the wooden chair located in relation to me?
Ground Truth: At your 6 o’clock.
Example Response: At your 7 o’clock.
Score: 4 (Minor discrepancy)
Example Response: At your 10 o’clock.
Score: 1 (Major discrepancy)
Object Reference:
Question: What is on the table behind me?
Ground Truth: A book, a pencil, and a monitor.
Example Response: a pencil and a monitor.
Score: 3 (Partial context)
Room Type or Affordance: (Provide context-specific details and examples)
Guidelines:
Score 5: Perfect or highly accurate response.
Score 1: Significant inaccuracies or discrepancies.
Score 2-4: Reflect partial correctness or minor errors.
Output only the score."""

PROMPT_SHA256 = hashlib.sha256(MSQA_JUDGE_PROMPT.encode("utf-8")).hexdigest()
DEFAULT_BASE_URL = "http://127.0.0.1:8011/v1"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}

Transport = Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]
"""``transport(url, json_body, headers, timeout) -> response json`` (tests inject a fake)."""


class JudgeError(RuntimeError):
    pass


def user_message(question: str, answer: str, gt: str) -> str:
    """MSQA's user prompt."""
    return "\n".join([f"Question: {question}", f"Answer: {answer}", f"Ground Truth: {gt}"])


def extract_score(reply: str) -> int | None:
    """MSQA's ``extract_number``: the first integer in the reply."""
    m = re.search(r"\d+", reply or "")
    return int(m.group(0)) if m else None


def _httpx_transport(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    import httpx

    r = httpx.post(url, json=body, headers=headers, timeout=timeout)
    r.raise_for_status()
    return r.json()


@dataclass
class JudgeConfig:
    base_url: str = DEFAULT_BASE_URL
    model: str = "openai/gpt-oss-20b"
    key_env: str | None = None
    temperature: float = 0.0
    max_tokens: int = 4096
    timeout_s: float = 300.0
    workers: int = 1
    max_calls: int = 2000
    allow_remote: bool = False
    extra_body: dict[str, Any] = field(default_factory=dict)

    def label(self) -> str:
        return (f"MSQA GPT-score prompt (sha256 {PROMPT_SHA256[:12]}), judge {self.model} at {self.base_url}, "
                f"T={self.temperature:g}, {self.workers} concurrent request(s)")


def _check_endpoint(cfg: JudgeConfig) -> None:
    host = urllib.parse.urlparse(cfg.base_url).hostname or ""
    if host not in LOCAL_HOSTS and not cfg.allow_remote:
        raise JudgeError(f"judge endpoint {cfg.base_url!r} is not local; pass --judge-allow-remote to use it")
    if cfg.workers < 1 or cfg.workers > 8:
        raise JudgeError("judge workers must be between 1 and 8")


def cache_key(cfg: JudgeConfig, question: str, answer: str, gt: str) -> str:
    h = hashlib.sha256(json.dumps([PROMPT_SHA256, cfg.model, cfg.temperature, question, answer, gt],
                                  ensure_ascii=False).encode("utf-8")).hexdigest()
    return h


class ScoreCache:
    """Append-only JSONL cache ``{"k", "score", "reply"}``."""

    def __init__(self, path: str | os.PathLike | None) -> None:
        self.path = Path(path) if path else None
        self.data: dict[str, int | None] = {}
        self._lock = threading.Lock()
        if self.path and self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                    self.data[r["k"]] = r["score"]
                except (ValueError, KeyError, TypeError):
                    continue

    def add(self, k: str, score: int | None, reply: str) -> None:
        with self._lock:
            self.data[k] = score
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"k": k, "score": score, "reply": reply[:200]}, ensure_ascii=False) + "\n")


def judge_items(items: Iterable[dict[str, str]], cfg: JudgeConfig, *, cache_path: str | os.PathLike | None = None,
                transport: Transport | None = None, log: Callable[[str], None] = lambda s: None
                ) -> tuple[dict[str, int | None], dict[str, Any]]:
    """Score ``items`` (``{"id", "question", "answer", "gt"}``) with the MSQA judge. Returns ``({id: score or
    None}, stats)``. Cached items are not sent; at most ``cfg.max_calls`` requests are made (retries included)."""
    _check_endpoint(cfg)
    transport = transport or _httpx_transport
    cache = ScoreCache(cache_path)
    headers = {"Content-Type": "application/json"}
    if cfg.key_env:
        key = os.environ.get(cfg.key_env)
        if not key:
            raise JudgeError(f"environment variable {cfg.key_env} is empty")
        headers["Authorization"] = f"Bearer {key}"
    url = cfg.base_url.rstrip("/") + "/chat/completions"
    items = list(items)
    scores: dict[str, int | None] = {}
    todo = []
    for it in items:
        k = cache_key(cfg, it["question"], it["answer"], it["gt"])
        if k in cache.data and cache.data[k] is not None:
            scores[it["id"]] = cache.data[k]
        else:
            todo.append((it, k))
    calls = {"n": 0}
    lock = threading.Lock()

    def one(it_k):
        it, k = it_k
        reply = ""
        for _attempt in range(2):
            with lock:
                if calls["n"] >= cfg.max_calls:
                    raise JudgeError(f"judge call cap reached ({cfg.max_calls}); raise --judge-max-calls")
                calls["n"] += 1
            body = {"model": cfg.model, "temperature": cfg.temperature, "max_tokens": cfg.max_tokens,
                    "messages": [{"role": "system", "content": MSQA_JUDGE_PROMPT},
                                 {"role": "user", "content": user_message(it["question"], it["answer"], it["gt"])}],
                    **cfg.extra_body}
            resp = None
            for net_try in range(3):
                try:
                    resp = transport(url, body, headers, cfg.timeout_s)
                    break
                except Exception as e:  # noqa: BLE001 - network errors: back off, then give up
                    if net_try == 2:
                        raise JudgeError(f"judge request failed: {e}") from e
                    time.sleep(2.0 * (net_try + 1))
            msg = ((resp or {}).get("choices") or [{}])[0].get("message") or {}
            reply = msg.get("content") or ""
            s = extract_score(reply)
            if s is not None:
                cache.add(k, s, reply)
                return it["id"], s
        cache.add(k, None, reply)
        return it["id"], None

    t0 = time.time()
    if todo:
        log(f"judge: {len(todo)} item(s) to score ({len(items) - len(todo)} cached) with {cfg.workers} worker(s)")
        with ThreadPoolExecutor(max_workers=cfg.workers) as ex:
            for i, s in ex.map(one, todo):
                scores[i] = s
    stats = {"label": cfg.label(), "prompt_sha256": PROMPT_SHA256, "model": cfg.model, "base_url": cfg.base_url,
             "temperature": cfg.temperature, "n_items": len(items), "n_cached": len(items) - len(todo),
             "n_requests": calls["n"], "n_unscored": sum(1 for v in scores.values() if v is None),
             "wall_s": round(time.time() - t0, 1)}
    return scores, stats


__all__ = ["DEFAULT_BASE_URL", "JudgeConfig", "JudgeError", "MSQA_JUDGE_PROMPT", "PROMPT_SHA256", "ScoreCache",
           "extract_score", "judge_items", "user_message"]
