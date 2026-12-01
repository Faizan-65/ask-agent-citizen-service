"""LLM clients: Gemini (primary), Groq and Ollama (alternatives), Null (offline).

Design goals (master prompt section 5 - zero budget, robust API usage):

* API keys are read ONLY from environment variables (.env), never hardcoded.
* Every call has a timeout, retries with exponential backoff, and clear
  exception types so agents can fall back gracefully.
* Successful responses are cached on disk (optionally) so experiments are
  resume-safe and do not waste free-tier quota.
* ``make_llm()`` never raises just because a key is missing - it returns a
  ``NullLLM`` that raises a clear error only when a generation is attempted.
  This lets the rest of the system (and the UI) run in offline mode.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional

import requests

from src.config import (
    Settings,
    ensure_dir,
    get_api_key,
    resolve_path,
)
from src.logging_config import get_logger

logger = get_logger("llm")


# ---------------------------------------------------------------
# Exceptions (callers catch these to trigger graceful fallbacks)
# ---------------------------------------------------------------
class LLMError(Exception):
    """Base class for all LLM problems."""


class LLMUnavailableError(LLMError):
    """No usable provider/key configured, or the local provider is down."""


class LLMConfigError(LLMError):
    """The provider rejected our credentials or configuration."""


class LLMQuotaError(LLMError):
    """Rate limit / daily quota exhausted after all retries."""


class LLMRequestError(LLMError):
    """The request kept failing for another reason (network, 5xx, empty)."""


# ---------------------------------------------------------------
# JSON helper used by agents that expect structured output
# ---------------------------------------------------------------
def extract_json(text: str) -> Optional[Any]:
    """Best-effort extraction of a JSON object/array from LLM text.

    Handles code fences and prose around the JSON. Returns None if no
    parseable JSON is found.
    """
    if not text:
        return None
    cleaned = text.strip()
    # Remove ```json ... ``` fences if present
    fence = re.search(r"```(?:json)?\s*(.+?)```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    # Fall back to the first balanced {...} or [...] block
    for opener, closer in (("{", "}"), ("[", "]")):
        start = cleaned.find(opener)
        if start == -1:
            continue
        depth = 0
        for idx in range(start, len(cleaned)):
            ch = cleaned[idx]
            if ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    candidate = cleaned[start : idx + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break
    return None


# ---------------------------------------------------------------
# Disk cache (quota friendly, resume friendly)
# ---------------------------------------------------------------
class ResponseCache:
    """Tiny JSON-file cache keyed by hash(provider|model|temperature|prompt)."""

    def __init__(self, cache_dir: str | Path, enabled: bool = True):
        self.enabled = enabled
        self.dir = ensure_dir(cache_dir) if enabled else None

    def _key(self, provider: str, model: str, temperature: float, prompt: str, system: str) -> str:
        payload = f"{provider}|{model}|{temperature:.3f}|{system}|{prompt}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]

    def get(self, provider, model, temperature, prompt, system) -> Optional[str]:
        if not self.enabled:
            return None
        path = self.dir / f"{self._key(provider, model, temperature, prompt, system)}.json"
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return data.get("response")
            except (json.JSONDecodeError, OSError):
                return None
        return None

    def put(self, provider, model, temperature, prompt, system, response: str) -> None:
        if not self.enabled or not response:
            return
        path = self.dir / f"{self._key(provider, model, temperature, prompt, system)}.json"
        try:
            path.write_text(
                json.dumps(
                    {
                        "provider": provider,
                        "model": model,
                        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "response": response,
                    },
                    ensure_ascii=False,
                    indent=0,
                ),
                encoding="utf-8",
            )
        except OSError as exc:  # cache failures must never crash the app
            logger.warning("Could not write LLM cache entry: %s", exc)


# ---------------------------------------------------------------
# Base client
# ---------------------------------------------------------------
class BaseLLM(ABC):
    """Common interface: one method, ``generate``."""

    provider_name = "base"
    model_name: str = "base-model"  # concrete clients set the real name

    def __init__(self, settings: Settings):
        self.settings = settings.llm
        self.cache = ResponseCache(
            settings.llm.cache_dir, enabled=settings.llm.cache_enabled
        )

    @abstractmethod
    def _call(self, prompt: str, system: Optional[str], temperature: float,
              max_output_tokens: int) -> str:
        """One raw provider call. Raises on failure; retry logic lives here."""

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        use_cache: bool = True,
    ) -> str:
        """Generate text with caching + retries + exponential backoff."""
        temp = self.settings.temperature if temperature is None else temperature
        max_tokens = max_output_tokens or self.settings.max_output_tokens

        if use_cache:
            cached = self.cache.get(
                self.provider_name, self.model_name, temp, prompt, system or ""
            )
            if cached is not None:
                logger.debug("LLM cache hit (%s)", self.model_name)
                return cached

        delay = self.settings.retry_base_delay_seconds
        last_error: Optional[Exception] = None
        for attempt in range(1, self.settings.max_retries + 1):
            try:
                response = self._call(prompt, system, temp, max_tokens)
                if use_cache:
                    self.cache.put(
                        self.provider_name, self.model_name, temp,
                        prompt, system or "", response,
                    )
                return response
            except LLMConfigError:
                raise  # retrying a bad key never helps
            except LLMQuotaError as exc:
                last_error = exc
                logger.warning(
                    "Quota/rate limit on attempt %s/%s: %s",
                    attempt, self.settings.max_retries, exc,
                )
            except (LLMRequestError, LLMUnavailableError) as exc:
                last_error = exc
                logger.warning(
                    "LLM request failed (attempt %s/%s): %s",
                    attempt, self.settings.max_retries, exc,
                )
            if attempt < self.settings.max_retries:
                time.sleep(delay)
                delay *= 2  # exponential backoff
        raise last_error or LLMRequestError("LLM request failed (unknown reason)")

    def describe(self) -> Dict[str, Any]:
        return {"provider": self.provider_name, "model": self.model_name,
                "cache_enabled": self.cache.enabled}


# ---------------------------------------------------------------
# Gemini (primary provider - free tier)
# ---------------------------------------------------------------
class GeminiLLM(BaseLLM):
    """Google Gemini via the official ``google-genai`` SDK."""

    provider_name = "gemini"

    def __init__(self, settings: Settings):
        super().__init__(settings)
        key = get_api_key("gemini")
        if not key or key.startswith("paste_your_key"):
            raise LLMUnavailableError(
                "No GEMINI_API_KEY found. Copy .env.example to .env and paste "
                "your free key from https://aistudio.google.com/apikey"
            )
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise LLMUnavailableError(
                "The google-genai package is not installed. Run: "
                "pip install google-genai"
            ) from exc
        self._types = types
        self.model_name = settings.llm.gemini.model
        self._timeout = settings.llm.request_timeout_seconds
        self._client = genai.Client(api_key=key, http_options=self._types.HttpOptions(timeout=self._timeout * 1000))

    def _classify(self, exc: Exception) -> str:
        text = str(exc).lower()
        code = getattr(exc, "code", None)
        if "api key" in text and ("not valid" in text or "invalid" in text):
            return "config"
        if code in (401, 403):
            return "config"
        if "429" in text or code == 429 or "resource_exhausted" in text or "quota" in text:
            return "quota"
        return "transient"

    def _call(self, prompt, system, temperature, max_output_tokens):
        try:
            config = self._types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                system_instruction=system or None,
            )
            response = self._client.models.generate_content(
                model=self.model_name, contents=prompt, config=config
            )
            text = (response.text or "").strip()
            if not text:
                raise LLMRequestError("Gemini returned an empty response "
                                      "(possibly safety-blocked).")
            return text
        except LLMRequestError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalised below
            kind = self._classify(exc)
            if kind == "config":
                raise LLMConfigError(
                    f"Gemini rejected the API key or request: {exc}"
                ) from exc
            if kind == "quota":
                raise LLMQuotaError(
                    "Gemini free-tier quota/rate limit reached. Wait a minute "
                    "and try again, or reduce calls (caching is on)."
                ) from exc
            raise LLMRequestError(f"Gemini request failed: {exc}") from exc

    def describe(self) -> Dict[str, Any]:
        return {**super().describe(), "key_present": True}


# ---------------------------------------------------------------
# Groq (free alternative, OpenAI-compatible REST API)
# ---------------------------------------------------------------
class GroqLLM(BaseLLM):
    provider_name = "groq"

    def __init__(self, settings: Settings):
        super().__init__(settings)
        key = get_api_key("groq")
        if not key:
            raise LLMUnavailableError(
                "No GROQ_API_KEY found. Get a free key at https://console.groq.com"
            )
        self.model_name = settings.llm.groq.model
        self._key = key
        self._timeout = settings.llm.request_timeout_seconds

    def _call(self, prompt, system, temperature, max_output_tokens):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        try:
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {self._key}"},
                json={
                    "model": self.model_name,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_output_tokens,
                },
                timeout=self._timeout,
            )
        except requests.RequestException as exc:
            raise LLMRequestError(f"Groq connection failed: {exc}") from exc
        if resp.status_code == 401:
            raise LLMConfigError(f"Groq rejected the API key (401).")
        if resp.status_code == 429:
            raise LLMQuotaError("Groq rate limit reached (429).")
        if resp.status_code >= 500:
            raise LLMRequestError(f"Groq server error ({resp.status_code}).")
        if resp.status_code != 200:
            raise LLMRequestError(
                f"Groq unexpected status {resp.status_code}: {resp.text[:200]}"
            )
        data = resp.json()
        try:
            return data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError) as exc:
            raise LLMRequestError(f"Groq returned an unexpected body: {data}") from exc


# ---------------------------------------------------------------
# Ollama (fully local, no key, no internet after model pull)
# ---------------------------------------------------------------
class OllamaLLM(BaseLLM):
    provider_name = "ollama"

    def __init__(self, settings: Settings):
        super().__init__(settings)
        self.model_name = settings.llm.ollama.model
        self._url = settings.llm.ollama.url.rstrip("/")
        self._timeout = settings.llm.request_timeout_seconds

    def _call(self, prompt, system, temperature, max_output_tokens):
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_output_tokens,
            },
        }
        if system:
            payload["system"] = system
        try:
            resp = requests.post(f"{self._url}/api/generate", json=payload,
                                 timeout=self._timeout)
        except requests.RequestException as exc:
            raise LLMUnavailableError(
                f"Could not reach Ollama at {self._url}. Is Ollama running? "
                "Start it with:  ollama serve   (and pull the model with: "
                f"ollama pull {self.model_name})"
            ) from exc
        if resp.status_code != 200:
            raise LLMRequestError(f"Ollama error {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        text = (data.get("response") or "").strip()
        if not text:
            raise LLMRequestError("Ollama returned an empty response.")
        return text


# ---------------------------------------------------------------
# Null provider (offline mode)
# ---------------------------------------------------------------
class NullLLM(BaseLLM):
    """Raises a clear error on every generation attempt.

    ``make_llm`` returns this when no provider is configured, so the whole
    application still boots: routing falls back to keyword rules and the
    answer agent shows retrieved excerpts instead of a generated answer.
    """

    provider_name = "none"

    def __init__(self, settings: Settings, reason: str = "No LLM provider configured."):
        super().__init__(settings)
        self.model_name = "none"
        self.reason = reason

    def _call(self, prompt, system, temperature, max_output_tokens):
        raise LLMUnavailableError(self.reason)


def make_llm(settings: Settings, provider: Optional[str] = None) -> BaseLLM:
    """Factory: build the configured client, or NullLLM in offline mode.

    This function never raises for a missing key - it degrades to NullLLM
    so the UI can still run in retrieval-only mode.
    """
    chosen = (provider or settings.llm.provider or "none").lower()
    try:
        if chosen == "gemini":
            return GeminiLLM(settings)
        if chosen == "groq":
            return GroqLLM(settings)
        if chosen == "ollama":
            return OllamaLLM(settings)
        if chosen == "none":
            return NullLLM(settings, "LLM provider set to 'none' (offline mode).")
        return NullLLM(settings, f"Unknown LLM provider '{chosen}'.")
    except LLMError as exc:
        logger.info("Falling back to offline mode: %s", exc)
        return NullLLM(settings, str(exc))
