"""Config: harness.toml if a TOML parser exists, env vars otherwise (env wins)."""
import json
import os
from typing import Any

try:
    import tomllib  # py3.11+
except ImportError:  # py3.9/3.10 fallback for local dev; containers are py3.12
    tomllib = None

from .models import DEFAULT_POLICY

DEFAULTS: dict[str, Any] = {
    "ollama_url": "http://localhost:11434",
    "model": "qwen2.5:7b",
    # --- BYOK: any OpenAI-compatible endpoint instead of local ollama ---
    "llm_provider": "ollama",   # "ollama" | "openai" (any /chat/completions endpoint)
    "llm_base_url": "",         # e.g. https://openrouter.ai/api/v1 (default api.openai.com/v1)
    "llm_api_key": "",          # your key — never logged, never returned by the API
    "core_url": "http://core:8000",
    "sandbox_url": "http://sandbox:8001",
    "workspace": "/workspace",
    "data_dir": "/data",
    "policy": DEFAULT_POLICY,
}


def load(path: str = "harness.toml") -> dict[str, Any]:
    cfg = dict(DEFAULTS)
    cfg["policy"] = dict(DEFAULT_POLICY)
    if tomllib and os.path.exists(path):
        with open(path, "rb") as f:
            file_cfg = tomllib.load(f)
        cfg["policy"].update(file_cfg.pop("policy", {}))
        cfg.update(file_cfg)
    env_json = os.environ.get("HARNESS_CONFIG")
    if env_json:
        env_cfg = json.loads(env_json)
        cfg["policy"].update(env_cfg.pop("policy", {}))
        cfg.update(env_cfg)
    for key in ("ollama_url", "model", "core_url", "sandbox_url",
                "llm_provider", "llm_base_url", "llm_api_key"):
        env = os.environ.get(key.upper())
        if env:
            cfg[key] = env
    # standard OPENAI_* names work too (docker/k8s tooling already sets them)
    if not cfg["llm_api_key"]:
        cfg["llm_api_key"] = os.environ.get("OPENAI_API_KEY", "")
    if not cfg["llm_base_url"]:
        cfg["llm_base_url"] = os.environ.get("OPENAI_BASE_URL", "")
    return cfg
