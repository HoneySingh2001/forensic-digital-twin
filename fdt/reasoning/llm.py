"""A small, provider-neutral client for large language models (standard library only).

Providers (config: llm.provider)
  ollama     a local model served by Ollama (https://ollama.com) - nothing leaves the PC
  openai     any OpenAI-compatible server (OpenAI, LM Studio, vLLM ...) - set llm.base_url
  anthropic  the Anthropic API
  mock       canned answers for testing the pipeline without a model
API keys are read from the environment variable named in llm.api_key_env, never from files.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, cfg: dict):
        self.provider = cfg["provider"]
        self.model = cfg["model"]
        self.base_url = (cfg.get("base_url") or "").rstrip("/")
        self.temperature = cfg.get("temperature", 0)
        self.timeout = cfg.get("timeout_s", 600)
        self.max_tokens = cfg.get("max_tokens", 1500)
        self.seed = cfg.get("seed")
        self.api_key = os.environ.get(cfg.get("api_key_env") or "", "")
        self.mock_answer = None                       # set by tests

    def _post(self, url: str, body: dict, headers: dict) -> dict:
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json", **headers})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                msg = e.read().decode("utf-8", "replace")[:300]
                if e.code in (429, 500, 502, 503) and attempt < 2:
                    time.sleep(5 * (attempt + 1))
                    continue
                raise LLMError(f"{self.provider} HTTP {e.code}: {msg}") from e
            except urllib.error.URLError as e:
                raise LLMError(f"cannot reach {url}: {e.reason} - is the model server running?") from e
            except (ConnectionError, TimeoutError, OSError) as e:   # e.g. server crashed while loading the model
                if attempt < 2:
                    time.sleep(10 * (attempt + 1))
                    continue
                raise LLMError(f"connection to the model server lost ({e}) - check that the server is running "
                               "and that the model fits into memory") from e
        raise LLMError("no answer after 3 attempts")

    def chat(self, system: str, user: str) -> str:
        t0 = time.perf_counter()
        if self.provider == "mock":
            out = self.mock_answer(system, user) if callable(self.mock_answer) else (self.mock_answer or "{}")
        elif self.provider == "ollama":
            body = dict(model=self.model, stream=False, format="json",
                        messages=[dict(role="system", content=system), dict(role="user", content=user)],
                        options=dict(temperature=self.temperature, **({"seed": self.seed} if self.seed is not None else {})))
            out = self._post(f"{self.base_url or 'http://localhost:11434'}/api/chat", body, {})["message"]["content"]
        elif self.provider == "openai":
            if not self.api_key and "openai.com" in (self.base_url or "https://api.openai.com"):
                raise LLMError("no API key - set the environment variable named in llm.api_key_env")
            body = dict(model=self.model, temperature=self.temperature, max_tokens=self.max_tokens,
                        response_format={"type": "json_object"},
                        messages=[dict(role="system", content=system), dict(role="user", content=user)],
                        **({"seed": self.seed} if self.seed is not None else {}))
            out = self._post(f"{self.base_url or 'https://api.openai.com'}/v1/chat/completions", body,
                             {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})["choices"][0]["message"]["content"]
        elif self.provider == "anthropic":
            if not self.api_key:
                raise LLMError("no API key - set the environment variable named in llm.api_key_env")
            body = dict(model=self.model, max_tokens=self.max_tokens, temperature=self.temperature, system=system,
                        messages=[dict(role="user", content=user)])
            r = self._post(f"{self.base_url or 'https://api.anthropic.com'}/v1/messages", body,
                           {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"})
            out = "".join(b.get("text", "") for b in r["content"] if b.get("type") == "text")
        else:
            raise LLMError(f"unknown provider {self.provider}")
        self.last_seconds = time.perf_counter() - t0
        return out


def parse_json(text: str) -> dict | None:
    """First JSON object in a model answer (tolerates code fences and text around it)."""
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("{"):] if "{" in t else t
    start = t.find("{")
    if start < 0:
        return None
    depth = 0
    for i, ch in enumerate(t[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(t[start:i + 1])
                except json.JSONDecodeError:
                    return None
    return None
