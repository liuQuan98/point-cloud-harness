"""Route presets and ``--llm`` specs: every shipped preset over ``httpx.MockTransport`` (URL, auth header, token
parameter, body shape), key sources (environment variable, key files), keyless local routes, model overrides,
offline specs, the absence of a live default, and key redaction for environment-variable keys. No network."""

import base64
import importlib.util
import json
import re
from pathlib import Path

import httpx
import pytest

from llm_fakes import FAKE_KEY, FakeServer, completion_body
from pcharness.llm import (Budget, GenConfig, ImagePart, LLMClient, Message, RequestCache, RouteError, TextPart,
                           load_route, no_llm_message, parse_llm_spec, resolve_route, route_names)
from pcharness.llm.routes import DEFAULT_CONFIG, REPO_ROOT, load_config

PNG = b"\x89PNG-fake-image"
ENV_KEY = "ENV-route-key-9876543210fedcba"
PRESETS = ("openai", "azure", "openrouter", "gemini", "anthropic", "vllm", "ollama", "lmstudio", "custom")
#: Every environment variable the shipped presets read; cleared so the developer's shell cannot leak into tests.
PRESET_ENV = ("OPENAI_API_KEY", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_DEPLOYMENT",
              "OPENAI_API_VERSION", "OPENROUTER_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "VLLM_API_KEY",
              "VLLM_BASE_URL", "OLLAMA_API_KEY", "OLLAMA_BASE_URL", "LMSTUDIO_API_KEY", "LMSTUDIO_BASE_URL",
              "PCH_BASE_URL", "PCH_MODEL", "PCH_API_KEY", "PCH_API_KEY_REQUIRED", "PCH_MAX_TOKENS_PARAM",
              "PCH_SEND_REASONING_EFFORT", "PCH_IMAGE_DETAIL", "PCH_LLM_CONFIG")

#: (route, env needed besides the key, expected URL, key variable, auth header, auth value prefix, token parameter,
#: reasoning_effort sent, image detail sent)
EXPECT = {
    "openai": ({}, "https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY", "authorization", "Bearer ",
               "max_completion_tokens", True, "high"),
    "azure": ({"AZURE_OPENAI_ENDPOINT": "https://res.openai.azure.com"},
              "https://res.openai.azure.com/openai/deployments/m-x/chat/completions?api-version=2024-10-21",
              "AZURE_OPENAI_API_KEY", "api-key", "", "max_completion_tokens", False, "high"),
    "openrouter": ({}, "https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY", "authorization",
                   "Bearer ", "max_tokens", False, "high"),
    "gemini": ({}, "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "GEMINI_API_KEY",
               "authorization", "Bearer ", "max_tokens", True, None),
    "anthropic": ({}, "https://api.anthropic.com/v1/chat/completions", "ANTHROPIC_API_KEY", "authorization",
                  "Bearer ", "max_completion_tokens", False, None),
    "vllm": ({}, "http://localhost:8000/v1/chat/completions", "VLLM_API_KEY", "authorization", "Bearer ",
             "max_tokens", False, None),
    "ollama": ({}, "http://localhost:11434/v1/chat/completions", "OLLAMA_API_KEY", "authorization", "Bearer ",
               "max_tokens", False, None),
    "lmstudio": ({}, "http://localhost:1234/v1/chat/completions", "LMSTUDIO_API_KEY", "authorization", "Bearer ",
                 "max_tokens", False, None),
    "custom": ({"PCH_BASE_URL": "https://llm.example.org/api/v1/"},
               "https://llm.example.org/api/v1/chat/completions", "PCH_API_KEY", "authorization", "Bearer ",
               "max_completion_tokens", False, None),
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in PRESET_ENV:
        monkeypatch.delenv(k, raising=False)


def client_for(spec, srv, run_dir, **kw):
    return LLMClient.from_config(spec, ledger_path=run_dir / "ledger.jsonl", transport=httpx.MockTransport(srv),
                                 sleep=lambda s, tok: False, session_id="s1", **kw)


def image_msgs():
    return [Message("system", "sys"), Message("user", [TextPart("what is this?"), ImagePart(PNG)])]


# ---------------------------------------------------------------- the shipped presets
def test_shipped_presets_and_budget_defaults():
    cfg = load_config()
    assert route_names(cfg) == list(PRESETS)
    b = cfg["budget"]
    assert (b["max_calls_per_session"], b["max_calls_per_day"], b["max_concurrency"]) == (200, 1000, 4)
    assert b.get("profiles") in ({}, None)
    for name in PRESETS:
        r = cfg[name]
        assert "api_key_file" not in r, name                  # no default key location anywhere
        assert r.get("model") in (None, "${AZURE_OPENAI_DEPLOYMENT:-}", "${PCH_MODEL:-}"), name
        assert r.get("max_output_tokens_param") in ("max_completion_tokens", "max_tokens", "${PCH_MAX_TOKENS_PARAM:-"
                                                    "max_completion_tokens}"), name


@pytest.mark.parametrize("route", PRESETS)
def test_preset_request_shape_with_env_key(route, run_dir, monkeypatch):
    env, url, key_var, header, prefix, tok, effort, detail = EXPECT[route]
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv(key_var, ENV_KEY)
    srv = FakeServer([completion_body("a cube")])
    c = client_for(f"{route}:m-x", srv, run_dir)
    r = c.complete(image_msgs(), GenConfig(reasoning_effort="high", max_completion_tokens=321), run_id="r")
    assert r.status == "success" and r.text == "a cube"
    req = srv.requests[0]
    assert str(req.url) == url
    assert req.headers[header] == f"{prefix}{ENV_KEY}"
    if header != "authorization":
        assert "authorization" not in req.headers
    body = json.loads(req.content)
    assert body["model"] == "m-x" and body[tok] == 321
    assert ({"max_tokens", "max_completion_tokens"} - {tok}).isdisjoint(body)
    assert ("reasoning_effort" in body) is effort and (not effort or body["reasoning_effort"] == "high")
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    text, img = body["messages"][1]["content"]
    assert text == {"type": "text", "text": "what is this?"} and img["type"] == "image_url"
    assert img["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(PNG).decode()
    assert img["image_url"].get("detail") == detail
    assert ENV_KEY not in c.ledger.path.read_text()


@pytest.mark.parametrize("route", ["openai", "azure", "openrouter", "gemini", "anthropic", "custom"])
def test_cloud_route_key_from_key_file(route, run_dir, monkeypatch, fake_key_file):
    """With the route's variable unset, the key comes from $PCH_API_KEY_FILE (set by the autouse fixture)."""
    env, url, key_var, header, prefix, *_ = EXPECT[route]
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    srv = FakeServer()
    assert client_for(f"{route}:m-x", srv, run_dir).complete(image_msgs(), run_id="r").status == "success"
    assert srv.requests[0].headers[header] == f"{prefix}{FAKE_KEY}"


def test_env_key_wins_over_key_files(run_dir, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", ENV_KEY)
    srv = FakeServer()
    client_for("openai:m", srv, run_dir).complete(image_msgs(), run_id="r")
    assert srv.requests[0].headers["authorization"] == f"Bearer {ENV_KEY}"


def test_per_route_key_file(run_dir, monkeypatch):
    kf = run_dir / "route_key.txt"
    kf.write_text("file-key-1\n")
    srv = FakeServer()
    client_for("openai:m", srv, run_dir, api_key_file=kf).complete(image_msgs(), run_id="r")
    assert srv.requests[0].headers["authorization"] == "Bearer file-key-1"


@pytest.mark.parametrize("route", ["openai", "azure", "openrouter", "gemini", "anthropic", "custom"])
def test_missing_key_names_the_variable_and_is_uncharged(route, run_dir, monkeypatch):
    env, _, key_var, *_ = EXPECT[route]
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("PCH_API_KEY_FILE")
    srv = FakeServer()
    c = client_for(f"{route}:m-x", srv, run_dir)
    r = c.complete(image_msgs(), run_id="r")
    assert r.status == "api_failure" and r.attempts == 0 and srv.calls == 0
    assert key_var in r.error and "PCH_API_KEY_FILE" in r.error
    assert c.budget_status("r").requests_used == 0


@pytest.mark.parametrize("route", ["vllm", "ollama", "lmstudio"])
def test_local_routes_run_keyless(route, run_dir):
    """No key variable: no auth header, and the shared $PCH_API_KEY_FILE (a cloud key) is not sent to localhost."""
    srv = FakeServer()
    r = client_for(f"{route}:m-x", srv, run_dir).complete(image_msgs(), run_id="r")
    assert r.status == "success"
    assert "authorization" not in srv.requests[0].headers
    assert FAKE_KEY not in str(srv.requests[0].headers)


def test_local_route_sends_its_key_when_set(run_dir, monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", ENV_KEY)
    monkeypatch.setenv("VLLM_BASE_URL", "http://gpu-box:9000/v1")
    srv = FakeServer()
    client_for("vllm:served", srv, run_dir).complete(image_msgs(), run_id="r")
    assert str(srv.requests[0].url) == "http://gpu-box:9000/v1/chat/completions"
    assert srv.requests[0].headers["authorization"] == f"Bearer {ENV_KEY}"


def test_azure_deployment_from_env_and_api_version_override(run_dir, monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://res.openai.azure.com/")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "my-deploy")
    monkeypatch.setenv("OPENAI_API_VERSION", "2025-04-01-preview")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", ENV_KEY)
    srv = FakeServer()
    c = client_for("azure", srv, run_dir)
    c.complete(image_msgs(), run_id="r")
    assert c.model == "my-deploy"
    assert str(srv.requests[0].url) == ("https://res.openai.azure.com/openai/deployments/my-deploy/chat/completions"
                                        "?api-version=2025-04-01-preview")


def test_azure_needs_endpoint(monkeypatch):
    with pytest.raises(RouteError, match="AZURE_OPENAI_ENDPOINT"):
        LLMClient.from_config("azure:dep", ledger_path=None)


def test_custom_route_from_env(run_dir, monkeypatch):
    monkeypatch.setenv("PCH_BASE_URL", "http://10.0.0.5:8080/v1")
    monkeypatch.setenv("PCH_MODEL", "my/model:latest")
    monkeypatch.setenv("PCH_API_KEY", ENV_KEY)
    monkeypatch.setenv("PCH_MAX_TOKENS_PARAM", "max_tokens")
    monkeypatch.setenv("PCH_SEND_REASONING_EFFORT", "true")
    monkeypatch.setenv("PCH_IMAGE_DETAIL", "low")
    srv = FakeServer()
    c = client_for("custom", srv, run_dir)
    c.complete(image_msgs(), GenConfig(max_completion_tokens=50), run_id="r")
    body = srv.bodies()[0]
    assert body["model"] == "my/model:latest" and body["max_tokens"] == 50 and body["reasoning_effort"] == "medium"
    assert body["messages"][1]["content"][1]["image_url"]["detail"] == "low"
    assert srv.requests[0].headers["authorization"] == f"Bearer {ENV_KEY}"


def test_custom_route_errors_name_the_variables(monkeypatch):
    with pytest.raises(RouteError, match="PCH_BASE_URL"):
        LLMClient.from_config("custom:m", ledger_path=None)
    monkeypatch.setenv("PCH_BASE_URL", "http://h/v1")
    with pytest.raises(RouteError, match="no default model"):
        LLMClient.from_config("custom", ledger_path=None)
    monkeypatch.setenv("PCH_API_KEY_REQUIRED", "maybe")
    with pytest.raises(RouteError, match="api_key_required"):
        LLMClient.from_config("custom:m", ledger_path=None)


def test_reasoning_effort_in_extra_is_sent_even_when_the_route_omits_it(run_dir):
    srv = FakeServer()
    client_for("vllm:m", srv, run_dir).complete(image_msgs(), GenConfig(extra={"reasoning_effort": "low"}),
                                                run_id="r")
    assert srv.bodies()[0]["reasoning_effort"] == "low"


def test_route_extra_headers_and_query(run_dir, monkeypatch):
    cfg = run_dir / "llm.yaml"
    cfg.write_text("gw:\n  base_url: https://gw.example.org/v1\n  model: base\n  api_key_env: GW_KEY\n"
                   "  headers: {X-Title: demo, X-Env: '${GW_TAG:-dev}'}\n  query: {tenant: t1}\n"
                   "  transient_400_markers: [busy_route]\n  max_concurrency: 2\nbudget: {max_concurrency: 3}\n")
    monkeypatch.setenv("PCH_LLM_CONFIG", str(cfg))
    monkeypatch.setenv("GW_KEY", ENV_KEY)
    srv = FakeServer([lambda req: httpx.Response(400, json={"error": {"code": "busy_route"}}), completion_body()])
    c = client_for("gw", srv, run_dir)
    assert c.route_max_concurrency == 2 and c.budget.max_concurrency == 3
    r = c.complete(image_msgs(), run_id="r")
    assert r.status == "success" and r.attempts == 2
    req = srv.requests[0]
    assert str(req.url) == "https://gw.example.org/v1/chat/completions?tenant=t1"
    assert req.headers["x-title"] == "demo" and req.headers["x-env"] == "dev"
    assert route_names() == ["gw"]


# ---------------------------------------------------------------- spec parsing
@pytest.mark.parametrize("spec, route, model", [
    ("openai", "openai", None),
    ("openai:some-model", "openai", "some-model"),
    ("ollama:qwen2.5vl:7b", "ollama", "qwen2.5vl:7b"),
    ("openrouter:vendor/model-1.5:free", "openrouter", "vendor/model-1.5:free"),
    ("vllm:/models/My.Model", "vllm", "/models/My.Model"),
])
def test_parse_route_specs(spec, route, model):
    s = parse_llm_spec(spec)
    assert (s.kind, s.route, s.model, s.live) == ("route", route, model, True)


@pytest.mark.parametrize("spec, kind, arg", [
    ("mock:a/b.txt", "mock", "a/b.txt"), ("mock:builtin", "mock", "builtin"),
    ("replay:outputs/runs/x", "replay", "outputs/runs/x"), ("replay:C:/runs/x", "replay", "C:/runs/x"),
])
def test_offline_specs_unchanged(spec, kind, arg):
    s = parse_llm_spec(spec)
    assert (s.kind, s.arg, s.live, s.route) == (kind, arg, False, None)


@pytest.mark.parametrize("spec, msg", [
    ("", "no model selected"), (None, "no model selected"), ("mock", "mock:FILE needs a file"),
    ("replay:", "replay:RUN_DIR needs a run directory"), ("openai:", "missing model name"),
    (":m", "missing route name"),
])
def test_bad_specs(spec, msg):
    with pytest.raises(RouteError, match=msg):
        parse_llm_spec(spec)


def test_model_override_and_unknown_route():
    r, b = load_route("anthropic:some-claude-model")
    assert r["model"] == "some-claude-model" and b["max_concurrency"] == 4
    assert load_route("anthropic")[0]["model"] is None
    with pytest.raises(RouteError, match="unknown route 'nope'.*openai, azure, openrouter"):
        load_route("nope:m")
    with pytest.raises(RouteError, match="has no default model: use --llm openai:MODEL"):
        resolve_route("openai", load_route("openai")[0])
    with pytest.raises(RouteError, match="offline spec"):
        load_route("mock:x")


def test_no_live_default_message_lists_presets():
    msg = no_llm_message()
    for name in PRESETS:
        assert name in msg
    assert "mock:FILE" in msg and "replay:RUN_DIR" in msg


def test_make_llm_requires_a_spec_and_keeps_offline_backends(run_dir):
    from pcharness.agent.backends import make_llm
    from pcharness.llm import MockLLM

    with pytest.raises(ValueError, match="no model selected"):
        make_llm(None, max_requests=3)
    with pytest.raises(ValueError, match="unknown route"):
        make_llm("nope", max_requests=3)
    script = run_dir / "s.txt"
    script.write_text('view.preset {"preset":"top"}\n')
    assert isinstance(make_llm(f"mock:{script}", max_requests=3), MockLLM)
    with pytest.raises(ValueError, match="needs a file"):
        make_llm("mock:", max_requests=3)
    with pytest.raises(FileNotFoundError):   # replay:RUN_DIR still goes to ScriptedReplayLLM (no recorded run here)
        make_llm(f"replay:{run_dir}", max_requests=3)
    c = make_llm("openai:some-model", max_requests=3)
    assert isinstance(c, LLMClient) and c.model == "some-model" and c.budget.max_requests_per_run == 3


def test_reserved_names_cannot_be_routes(run_dir, monkeypatch):
    cfg = run_dir / "bad.yaml"
    cfg.write_text("mock:\n  base_url: http://x/v1\n")
    monkeypatch.setenv("PCH_LLM_CONFIG", str(cfg))
    with pytest.raises(RouteError, match="route names may not be"):
        route_names()


# ---------------------------------------------------------------- key hygiene for environment-variable keys
def test_env_key_never_leaks(run_dir, monkeypatch, caplog):
    import logging

    caplog.set_level(logging.DEBUG)
    monkeypatch.setenv("OPENAI_API_KEY", ENV_KEY)
    monkeypatch.delenv("PCH_API_KEY_FILE")
    echo = lambda req: httpx.Response(401, text=f"bad key {req.headers['authorization']}")  # noqa: E731
    srv = FakeServer([echo, completion_body("fine")])
    cache = RequestCache(run_dir / "cache")
    c = client_for("openai:m", srv, run_dir, cache=cache, budget=Budget(max_requests_per_run=5))
    r1 = c.complete(image_msgs(), run_id="r")
    r2 = c.complete(image_msgs(), run_id="r")
    assert r1.status == "api_failure" and "[REDACTED]" in r1.error and ENV_KEY not in r1.error
    assert r2.status == "success"
    blobs = [caplog.text, c.ledger.path.read_text(), repr(c), repr(c.__dict__), repr(c.settings), repr(r1),
             repr(r2), json.dumps(r1.to_event_payload()), json.dumps(r2.to_event_payload()), r1.request_hash]
    blobs += [p.read_text() for p in run_dir.rglob("*") if p.is_file() and p.suffix != ".lock"]
    for b in blobs:
        assert ENV_KEY not in b


def test_key_errors_never_contain_the_value(run_dir, monkeypatch):
    kf = run_dir / "empty_key.txt"
    kf.write_text("  \n")
    monkeypatch.setenv("PCH_API_KEY_FILE", str(kf))
    r = client_for("openai:m", FakeServer(), run_dir).complete(image_msgs(), run_id="r")
    assert r.status == "api_failure" and "empty" in r.error and str(kf) in r.error


# ---------------------------------------------------------------- hygiene of the shipped files
def test_no_provider_specific_defaults_in_llm_code_and_config():
    banned = re.compile("|".join(["token" + "wave", "as" + "tra", r"gpt-?" + "6", "secrets" + "/"]), re.I)
    files = [DEFAULT_CONFIG, REPO_ROOT / "scripts" / "ping_llm.py", *sorted((REPO_ROOT / "pcharness" / "llm")
                                                                            .glob("*.py"))]
    for f in files:
        hits = [ln for ln in f.read_text(encoding="utf-8").splitlines() if banned.search(ln)]
        assert not hits, (f, hits)


# ---------------------------------------------------------------- ping script (fake transport)
def _ping():
    path = REPO_ROOT / "scripts" / "ping_llm.py"
    spec = importlib.util.spec_from_file_location("ping_llm_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ping_script_one_call(run_dir, monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", ENV_KEY)
    srv = FakeServer([completion_body("OK")])
    ping = _ping()
    code = ping.main(["--llm", "openai:tiny", "--ledger", str(run_dir / "l.jsonl")],
                     transport=httpx.MockTransport(srv))
    out = capsys.readouterr()
    assert code == 0 and srv.calls == 1
    assert "status=success" in out.out and "latency=" in out.out and "total_tokens" in out.out
    assert srv.bodies()[0]["max_completion_tokens"] == 256 and srv.bodies()[0]["reasoning_effort"] == "low"
    assert ENV_KEY not in out.out + out.err


def test_ping_script_errors(run_dir, capsys):
    ping = _ping()
    assert ping.main(["--llm", "openai", "--ledger", str(run_dir / "l.jsonl")]) == 2
    assert "no default model" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        ping.main([])
    srv = FakeServer([401])
    assert ping.main(["--llm", "openai:m", "--ledger", str(run_dir / "l.jsonl")],
                     transport=httpx.MockTransport(srv)) == 1
    assert "status=api_failure" in capsys.readouterr().out


def test_config_path_is_inside_the_repo():
    assert Path(DEFAULT_CONFIG).is_relative_to(REPO_ROOT)
