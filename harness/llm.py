"""LLM clients with JSON-mode and a repair round-trip.

Small local models mangle JSON; this is the single failure isolation point.
Two backends, one interface (chat/chat_json/ping): `LLM` talks to Ollama,
`OpenAICompatLLM` talks to any OpenAI-compatible /chat/completions endpoint
with your own API key (BYOK). `make_llm(cfg)` picks between them.
"""
import json
import os
import threading
from typing import Any

import httpx
import ollama

# Bound structured replies (decompose/judge): a runaway JSON generation on a
# CPU-bound box holds the runner's only slot for minutes — cap it instead.
# Prose (writers) stays unbounded. 0 = unbounded.
JSON_NUM_PREDICT = int(os.environ.get("LLM_JSON_NUM_PREDICT", "768"))


class LLMAPIError(RuntimeError):
    """Non-2xx from a hosted LLM endpoint. `status_code` drives the agent's
    infra-vs-node triage (_llm_down): 5xx/429 release the node for a lease
    requeue instead of burning its repair attempts."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(f"HTTP {status_code}: {detail[:300]}")
        self.status_code = status_code


class LLM:
    def tl_counts(self) -> list[int]:
        """This thread's [calls, tokens_in, tokens_out] on the shared client:
        when one agent handles several nodes concurrently, per-node usage must
        be attributed per thread, not from the shared counters."""
        tl = getattr(self, "_tl", None)
        if tl is None:      # instances built without __init__ (tests, seams)
            tl = self._tl = threading.local()
        c = getattr(tl, "counts", None)
        if c is None:
            c = tl.counts = [0, 0, 0]
        return c

    def __init__(self, url: str, model: str, timeout: float = 300.0):
        self._tl = threading.local()
        self.client = ollama.Client(host=url, timeout=timeout)
        self.model = model
        self.endpoint = url
        self.calls = 0
        self.tokens_in = 0     # measured usage from the provider's own counts
        self.tokens_out = 0

    def chat(self, system: str, prompt: str, json_mode: bool = True,
             model: str = "", temperature: float | None = None,
             schema: dict[str, Any] | None = None,
             num_predict: int = 0) -> str:
        """One chat call. model/temperature override per run (run params); the
        default model comes from the constructor (env MODEL). A JSON schema goes
        to Ollama's `format` (structured outputs) instead of prose-described JSON.
        num_predict > 0 caps the reply length."""
        self.calls += 1
        self.tl_counts()[0] += 1
        kw: dict[str, Any] = {}
        if json_mode:
            kw["format"] = schema if schema else "json"
        opts: dict[str, Any] = {}
        if temperature is not None:
            opts["temperature"] = temperature
        if num_predict > 0:
            opts["num_predict"] = num_predict
        if opts:
            kw["options"] = opts
        r = self.client.chat(
            model=model or self.model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": prompt}],
            **kw,
        )
        self.tokens_in += r.get("prompt_eval_count", 0) or 0
        self.tokens_out += r.get("eval_count", 0) or 0
        tl = self.tl_counts()
        tl[1] += r.get("prompt_eval_count", 0) or 0
        tl[2] += r.get("eval_count", 0) or 0
        return r["message"]["content"]

    def chat_json(self, system: str, prompt: str, repairs: int = 2,
                  model: str = "", temperature: float | None = None,
                  schema: dict[str, Any] | None = None,
                  num_predict: int = JSON_NUM_PREDICT) -> dict[str, Any] | None:
        """Ask for JSON; on parse failure, feed the error back and let the model fix it."""
        err = ""
        for _ in range(1 + repairs):
            out = self.chat(system, prompt + err, model=model, temperature=temperature,
                            schema=schema, num_predict=num_predict)
            try:
                return json.loads(self._extract(out))
            except (json.JSONDecodeError, ValueError) as e:
                err = f"\n\nYour previous reply was not valid JSON ({e}). Reply with corrected JSON only."
        return None

    @staticmethod
    def _extract(text: str) -> str:
        """Tolerate markdown fences / prose around the JSON object."""
        text = text.strip()
        if text.startswith("```"):
            text = text.split("```", 2)[1].lstrip("json\n ")
            text = text.rsplit("```", 1)[0]
        start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=0)
        return text[start:]


class OpenAICompatLLM(LLM):
    """BYOK backend: any OpenAI-compatible /chat/completions endpoint (OpenAI,
    OpenRouter, Groq, DeepSeek, Together, xAI, vLLM, llama.cpp server, ...).
    Same interface as the Ollama client — repair loop and ensembles are shared.
    shortcut: response_format is always sent (json_object / json_schema); an
    endpoint that rejects it fails the call loudly — upgrade with a no-format
    fallback if such a provider shows up."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 300.0):
        self._tl = threading.local()
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.endpoint = self.base_url
        self.calls = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.client = httpx.Client(timeout=timeout, headers=(
            {"Authorization": f"Bearer {api_key}"} if api_key else {}))

    def chat(self, system: str, prompt: str, json_mode: bool = True,
             model: str = "", temperature: float | None = None,
             schema: dict[str, Any] | None = None,
             num_predict: int = 0) -> str:
        self.calls += 1
        self.tl_counts()[0] += 1
        body: dict[str, Any] = {
            "model": model or self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": prompt}],
        }
        if json_mode:
            body["response_format"] = (
                {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema}}
                if schema else {"type": "json_object"})
        if temperature is not None:
            body["temperature"] = temperature
        if num_predict > 0:
            body["max_tokens"] = num_predict
        r = self.client.post(self.base_url + "/chat/completions", json=body)
        if r.status_code != 200:
            raise LLMAPIError(r.status_code, r.text)
        data = r.json()
        u = data.get("usage") or {}
        self.tokens_in += u.get("prompt_tokens", 0) or 0
        self.tokens_out += u.get("completion_tokens", 0) or 0
        tl = self.tl_counts()
        tl[1] += u.get("prompt_tokens", 0) or 0
        tl[2] += u.get("completion_tokens", 0) or 0
        return (data["choices"][0]["message"]["content"] or "")


def make_llm(cfg: dict[str, Any]) -> LLM:
    """Pick the backend from config (harness.toml / env): an API key or base URL
    (or llm_provider="openai") selects the BYOK endpoint, anything else keeps
    the local Ollama default."""
    provider = str(cfg.get("llm_provider") or "ollama").lower()
    key = cfg.get("llm_api_key") or ""
    base = str(cfg.get("llm_base_url") or "").rstrip("/")
    if provider == "openai" or key or base:
        return OpenAICompatLLM(base or "https://api.openai.com/v1", key,
                               cfg["model"])
    return LLM(cfg["ollama_url"], cfg["model"])
