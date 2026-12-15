"""Fake HTTP server and response bodies for the LLM client tests (MockTransport handler; no network)."""

import json
import threading

import httpx

FAKE_KEY = "FAKE-test-key-0123456789abcdef"


def completion_body(text="OK", finish="stop", usage=None, refusal=None, model="m-test"):
    """A chat-completions JSON body."""
    msg = {"role": "assistant", "content": text}
    if refusal:
        msg["refusal"] = refusal
    return {"id": "x", "model": model, "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": usage or {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12,
                               "completion_tokens_details": {"reasoning_tokens": 1}}}


class FakeServer:
    """Scripted ``httpx.MockTransport`` handler. Each item: dict body (200), int status, (status, headers), an
    Exception to raise, or a callable(request) -> httpx.Response. Records requests and max concurrency."""

    def __init__(self, items=None, default=None):
        self.items = list(items or [])
        self.default = default
        self.requests = []
        self._lock = threading.Lock()
        self.in_flight = 0
        self.max_in_flight = 0

    @property
    def calls(self):
        return len(self.requests)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        with self._lock:
            self.requests.append(request)
            item = self.items.pop(0) if self.items else self.default
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if item is None:
                return httpx.Response(200, json=completion_body())
            if isinstance(item, BaseException):
                raise item
            if callable(item):
                return item(request)
            if isinstance(item, int):
                return httpx.Response(item, json={"error": {"message": "fail"}})
            if isinstance(item, tuple):
                return httpx.Response(item[0], headers=item[1], json={"error": {"message": "fail"}})
            return httpx.Response(200, json=item)
        finally:
            with self._lock:
                self.in_flight -= 1

    def bodies(self):
        return [json.loads(r.content) for r in self.requests]
