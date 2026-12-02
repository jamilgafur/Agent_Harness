"""LLM clients: structured-output format, bounded JSON generations, BYOK backend."""
import pytest

from harness import config
from harness.agent.base import _llm_down
from harness.llm import (
    JSON_NUM_PREDICT,
    LLM,
    LLMAPIError,
    OpenAICompatLLM,
    make_llm,
)


class _Cap:
    """Fake ollama.Client: captures kwargs, replies valid JSON."""

    def __init__(self):
        self.kw = None

    def chat(self, model, messages, **kw):
        self.kw = kw
        return {"message": {"content": '{"ok": true}'}}


def _llm():
    bot = object.__new__(LLM)
    bot.client = _Cap()
    bot.model, bot.calls = "m", 0
    bot.tokens_in = bot.tokens_out = 0
    return bot


def test_schema_goes_to_format_structured_outputs():
    bot = _llm()
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    out = bot.chat_json("s", "p", schema=schema)
    assert out == {"ok": True}
    assert bot.client.kw["format"] == schema


def test_json_generation_is_bounded_by_num_predict():
    # decompose/judge replies are small; a runaway generation must not hold the
    # runner's only slot for minutes on a CPU-bound box
    bot = _llm()
    bot.chat_json("s", "p")
    assert bot.client.kw["options"]["num_predict"] == JSON_NUM_PREDICT


def test_prose_calls_stay_unbounded_and_unformatted():
    bot = _llm()
    bot.chat("s", "p", json_mode=False, temperature=0.2)
    assert "format" not in bot.client.kw
    assert "num_predict" not in bot.client.kw.get("options", {})


def test_chat_json_feeds_the_error_back_and_repairs():
    # small models mangle JSON; the repair round-trip is the isolation point
    class _BadThenGood:
        def __init__(self):
            self.prompts = []

        def chat(self, model, messages, **kw):
            self.prompts.append(messages[-1]["content"])
            return {"message": {"content": '{"ok": tru' if len(self.prompts) == 1
                                    else '{"ok": true}'}}

    bot = _llm()
    bot.client = _BadThenGood()
    out = bot.chat_json("s", "p", repairs=2)
    assert out == {"ok": True}
    assert "not valid JSON" in bot.client.prompts[1]        # error went back to the model


def test_chat_json_returns_none_when_repairs_run_out():
    class _AlwaysBad:
        def chat(self, model, messages, **kw):
            return {"message": {"content": "not json at all"}}

    bot = _llm()
    bot.client = _AlwaysBad()
    assert bot.chat_json("s", "p", repairs=1) is None
    assert bot.calls == 2                                    # 1 try + 1 repair, then stop


def test_measured_token_usage_is_accumulated():
    class _U:
        def chat(self, model, messages, **kw):
            return {"message": {"content": "hi"},
                    "prompt_eval_count": 7, "eval_count": 3}

    bot = _llm()
    bot.client = _U()
    bot.chat("s", "p", json_mode=False)
    bot.chat("s", "p", json_mode=False)
    assert (bot.tokens_in, bot.tokens_out) == (14, 6)        # provider's own counts


def test_byok_measured_token_usage_is_accumulated():
    class _U:
        def post(self, url, json=None):
            class R:
                status_code = 200

                def json(self):
                    return {"choices": [{"message": {"content": "hi"}}],
                            "usage": {"prompt_tokens": 5, "completion_tokens": 2}}
            return R()

    bot = OpenAICompatLLM("http://x/v1", "k", "m")
    bot.client = _U()
    bot.chat("s", "p", json_mode=False)
    assert (bot.tokens_in, bot.tokens_out) == (5, 2)


# ---------- BYOK: OpenAI-compatible hosted endpoints ----------
class _Resp:
    def __init__(self, content='{"ok": true}', status_code=200):
        self.status_code, self._c, self.text = status_code, content, content

    def json(self):
        return {"choices": [{"message": {"content": self._c}}]}


class _CapHTTP:
    """Fake httpx.Client: captures the POST body, replies one canned message."""

    def __init__(self, resp: _Resp | None = None):
        self.url, self.kw, self.resp = "", None, resp or _Resp()

    def post(self, url, json=None, **kw):
        self.url, self.kw = url, json
        return self.resp


def _byok(resp: _Resp | None = None) -> OpenAICompatLLM:
    bot = object.__new__(OpenAICompatLLM)
    bot.base_url, bot.api_key = "https://api.example.com/v1", "sk-test"
    bot.model, bot.calls = "m", 0
    bot.tokens_in = bot.tokens_out = 0
    bot.client = _CapHTTP(resp)
    return bot


def test_byok_auth_header_and_endpoint():
    bot = OpenAICompatLLM("https://api.example.com/v1/", "sk-test", "m")
    assert bot.client.headers["Authorization"] == "Bearer sk-test"
    assert bot.base_url == "https://api.example.com/v1"


def test_byok_request_shape():
    bot = _byok()
    bot.chat("s", "p", temperature=0.3, num_predict=64)
    assert bot.client.url == "https://api.example.com/v1/chat/completions"
    body = bot.client.kw
    assert body["model"] == "m"
    assert body["messages"] == [{"role": "system", "content": "s"},
                                {"role": "user", "content": "p"}]
    assert body["response_format"] == {"type": "json_object"}
    assert body["max_tokens"] == 64 and body["temperature"] == 0.3


def test_byok_schema_maps_to_json_schema_and_model_overrides():
    bot = _byok()
    out = bot.chat_json("s", "p", model="gpt-x", schema={"type": "object"})
    assert out == {"ok": True}
    body = bot.client.kw
    assert body["model"] == "gpt-x"
    assert body["response_format"] == {"type": "json_schema",
                                       "json_schema": {"name": "reply", "schema": {"type": "object"}}}


def test_byok_prose_omits_response_format_and_caps():
    bot = _byok()
    bot.chat("s", "p", json_mode=False)
    assert "response_format" not in bot.client.kw
    assert "max_tokens" not in bot.client.kw


def test_byok_errors_triage_infra_vs_node():
    # 5xx/429 = infra paused (release the node), 4xx = this node is bad
    assert _llm_down(LLMAPIError(429, "slow down"))
    assert _llm_down(LLMAPIError(503, "overloaded"))
    assert not _llm_down(LLMAPIError(400, "bad request"))
    bot = _byok(_Resp(content="nope", status_code=500))
    with pytest.raises(LLMAPIError) as e:
        bot.chat("s", "p")
    assert e.value.status_code == 500 and _llm_down(e.value)


def test_make_llm_selects_backend():
    plain = make_llm({"ollama_url": "http://o:1", "model": "m"})
    assert type(plain) is LLM and plain.model == "m"
    byok = make_llm({"ollama_url": "http://o:1", "model": "m",
                     "llm_base_url": "https://openrouter.ai/api/v1/",
                     "llm_api_key": "sk"})
    assert isinstance(byok, OpenAICompatLLM)
    assert byok.base_url == "https://openrouter.ai/api/v1"
    oai = make_llm({"ollama_url": "http://o:1", "model": "m", "llm_provider": "openai"})
    assert isinstance(oai, OpenAICompatLLM) and oai.base_url == "https://api.openai.com/v1"


def test_config_env_byok(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_API_KEY", "sk-env")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    cfg = config.load("no-such-harness.toml")
    assert (cfg["llm_provider"], cfg["llm_api_key"], cfg["llm_base_url"]) == \
        ("openai", "sk-env", "https://api.groq.com/openai/v1")


def test_config_openai_env_fallback(monkeypatch):
    for v in ("LLM_API_KEY", "LLM_BASE_URL"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fallback")
    monkeypatch.setenv("OPENAI_BASE_URL", "")
    cfg = config.load("no-such-harness.toml")
    assert cfg["llm_api_key"] == "sk-fallback"
