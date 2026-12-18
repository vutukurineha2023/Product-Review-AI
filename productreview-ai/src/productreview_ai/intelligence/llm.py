"""Provider-agnostic LLM client (OpenAI, Anthropic, Gemini, Groq) over plain REST.

``provider: auto`` uses the first provider whose API key is present:
OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY (or GOOGLE_API_KEY), GROQ_API_KEY.
With no key, ``OfflineLLM`` is used: a deterministic template writer that turns the
same structured input into the same JSON shape, so the pipeline, tests and
dashboard always run. Reports record which provider produced them.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Callable

import requests

log = logging.getLogger(__name__)

KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY"}
# Tried in order when the configured model is retired or unavailable on the account.
FALLBACK_MODELS = {"groq": ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "meta-llama/llama-4-maverick-17b-128e-instruct",
                            "llama-3.1-8b-instant"],
                   "openai": ["gpt-4o-mini"], "gemini": ["gemini-2.5-flash", "gemini-2.0-flash"]}


_WORKING: dict[tuple[str, str], str] = {}


class LLMError(RuntimeError):
    pass


def extract_json(text: str) -> dict:
    """Parse the first JSON object in a model response (tolerates ``` fences / prose)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise LLMError("no JSON object in response")
    return json.loads(text[start:end + 1])


class LLMClient:
    def __init__(self, provider: str, model: str, temperature: float = 0.2, max_tokens: int = 1800, timeout: int = 120):
        self.provider, self.model = provider, model
        self.temperature, self.max_tokens, self.timeout = temperature, max_tokens, timeout
        self.api_key = os.getenv(KEYS[provider], "") or (os.getenv("GOOGLE_API_KEY", "") if provider == "gemini" else "")
        if not self.api_key:
            raise LLMError(f"{KEYS[provider]} not set")

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model}"

    def complete_json(self, system: str, user: str, retries: int = 2) -> dict:
        last: Exception | None = None
        for attempt in range(retries + 1):
            try:
                return extract_json(self._call_with_fallback(system, user))
            except requests.HTTPError as exc:
                last = exc
                resp = exc.response
                if resp is not None and resp.status_code == 429:  # rate limit: wait as told (bounded), then retry
                    try:
                        wait = float(resp.headers.get("retry-after", "4"))
                    except ValueError:
                        wait = 4.0
                    time.sleep(min(max(wait, 1.0), 20.0))
                    continue
                if resp is not None and resp.status_code in (400, 401, 403, 404):
                    break  # bad key / request: retrying will not help
                time.sleep(2 ** attempt)
            except (requests.RequestException, LLMError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
                last = exc
                log.warning("LLM call failed (%s), attempt %d", exc, attempt + 1)
                time.sleep(2 ** attempt)
        raise LLMError(f"LLM failed: {last}")

    def _call_with_fallback(self, system: str, user: str) -> str:
        """Call the configured model; if the provider says that model does not exist / was retired, try the next one."""
        known = _WORKING.get((self.provider, self.model))
        first = known or self.model
        candidates = [first] + [m for m in FALLBACK_MODELS.get(self.provider, []) if m != first]
        configured = self.model
        last: requests.HTTPError | None = None
        for model in candidates:
            if not model:
                continue
            self.model = model
            try:
                out = self._call(system, user)
                _WORKING[(self.provider, configured)] = model  # remember, so later calls skip retired models
                return out
            except requests.HTTPError as exc:
                body = (exc.response.text or "").lower() if exc.response is not None else ""
                code = exc.response.status_code if exc.response is not None else 0
                if code in (400, 404) and "model" in body and any(w in body for w in ("decommission", "not found", "does not exist",
                                                                                      "not supported", "invalid model", "no longer")):
                    log.warning("model %s unavailable, trying the next one", model)
                    last = exc
                    continue
                raise
        raise last or LLMError("no model available")

    def _call(self, system: str, user: str) -> str:
        p = self.provider
        if p in ("openai", "groq"):
            url = "https://api.openai.com/v1/chat/completions" if p == "openai" else "https://api.groq.com/openai/v1/chat/completions"
            r = requests.post(url, timeout=self.timeout, headers={"Authorization": f"Bearer {self.api_key}"}, json={
                "model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        if p == "anthropic":
            r = requests.post("https://api.anthropic.com/v1/messages", timeout=self.timeout,
                              headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
                              json={"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature,
                                    "system": system, "messages": [{"role": "user", "content": user}]})
            r.raise_for_status()
            return "".join(b.get("text", "") for b in r.json()["content"])
        if p == "gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
            r = requests.post(url, params={"key": self.api_key}, timeout=self.timeout, json={
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"temperature": self.temperature, "maxOutputTokens": self.max_tokens,
                                     "responseMimeType": "application/json"}})
            r.raise_for_status()
            return r.json()["candidates"][0]["content"]["parts"][0]["text"]
        raise LLMError(f"unknown provider {p}")


class OfflineLLM:
    """Deterministic stand-in used when no API key is configured."""

    name = "offline-template"

    def __init__(self, writers: dict[str, Callable[[dict], dict]] | None = None):
        self.writers = writers or {}

    def complete_json(self, system: str, user: str, retries: int = 0) -> dict:
        payload = json.loads(user.split("<<DATA>>", 1)[1].split("<</DATA>>", 1)[0])
        task = payload.get("task")
        if task not in self.writers:
            raise LLMError(f"no offline writer for task {task}")
        return self.writers[task](payload)


def get_llm(cfg: dict, offline_writers: dict | None = None):
    provider = (os.getenv("PRAI_LLM_PROVIDER") or cfg.get("provider", "auto")).lower()
    models = cfg.get("models", {})
    if provider == "auto":
        provider = next((p for p, k in KEYS.items() if os.getenv(k) or (p == "gemini" and os.getenv("GOOGLE_API_KEY"))), "offline")
    if provider == "offline":
        return OfflineLLM(offline_writers)
    try:
        return LLMClient(provider, os.getenv("PRAI_LLM_MODEL") or models.get(provider, "") or FALLBACK_MODELS.get(provider, [""])[0], cfg.get("temperature", 0.2),
                         cfg.get("max_tokens", 1800))
    except LLMError as exc:
        log.warning("%s - falling back to offline mode", exc)
        return OfflineLLM(offline_writers)
