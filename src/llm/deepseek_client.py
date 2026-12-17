"""DeepSeek chat client (OpenAI-compatible HTTP API).

Standard-library only so the core pipeline runs before any extra dependency is
installed. Features:
- on-disk response cache keyed by the exact request payload (reproducible + cheap),
- retries with exponential backoff for transient errors,
- token usage accounting + append-only usage log.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import load_dotenv, resolve_path


class LLMError(RuntimeError):
    """Raised when the LLM call fails or returns an unparsable payload."""


@dataclass
class LLMUsage:
    api_calls: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


def parse_json_object(text: str) -> dict:
    """Parse a JSON object from an LLM reply, tolerating markdown code fences."""
    if text is None:
        raise LLMError("Empty LLM response")
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        start, end = s.find("{"), s.rfind("}")
        if start == -1 or end <= start:
            raise LLMError(f"LLM response is not valid JSON: {s[:200]!r}")
        try:
            obj = json.loads(s[start:end + 1])
        except json.JSONDecodeError as exc:
            raise LLMError(f"LLM response is not valid JSON: {s[:200]!r}") from exc
    if not isinstance(obj, dict):
        raise LLMError(f"Expected a JSON object, got {type(obj).__name__}")
    return obj


class DeepSeekClient:
    """Thin wrapper around DeepSeek's OpenAI-compatible /chat/completions endpoint."""

    def __init__(self, llm_cfg: dict, api_key: str | None = None):
        load_dotenv()
        self.cfg = dict(llm_cfg or {})
        self.base_url = str(self.cfg.get("base_url", "https://api.deepseek.com")).rstrip("/")
        self.model = str(self.cfg.get("model", "deepseek-chat"))
        self.temperature = float(self.cfg.get("temperature", 0.0))
        self.max_tokens = int(self.cfg.get("max_tokens", 512))
        self.timeout = float(self.cfg.get("timeout", 60))
        self.max_retries = int(self.cfg.get("max_retries", 3))
        self.cache_dir = resolve_path(self.cfg.get("cache_dir", "outputs/cache/llm"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.usage_log = resolve_path(self.cfg.get("usage_log", "outputs/llm_usage.jsonl"))
        self.usage_log.parent.mkdir(parents=True, exist_ok=True)
        # An explicitly passed key (even "") wins over the environment; None means "use env".
        self.api_key = api_key if api_key is not None else os.environ.get("DEEPSEEK_API_KEY", "")
        self.usage = LLMUsage()
        self._lock = threading.Lock()
        self._local = threading.local()

    def thread_calls(self) -> int:
        """Number of logical LLM requests made by the current thread.

        Cached responses count as requests too: this measures how many LLM calls a
        method needs, independent of whether the response was served from cache.
        """
        return int(getattr(self._local, "calls", 0))

    # ------------------------------------------------------------------ helpers
    def _build_payload(
        self,
        messages: list[dict],
        temperature: float | None,
        max_tokens: int | None,
        response_format: dict | None,
    ) -> dict:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else float(temperature),
            "max_tokens": self.max_tokens if max_tokens is None else int(max_tokens),
            "stream": False,
        }
        if response_format:
            payload["response_format"] = response_format
        return payload

    @staticmethod
    def _cache_key(payload: dict) -> str:
        blob = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _log_usage(self, purpose: str, cache_key: str, usage: dict) -> None:
        record = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "purpose": purpose,
            "model": self.model,
            "cache_key": cache_key,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "total_tokens": int(usage.get("total_tokens") or 0),
        }
        with self.usage_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _request(self, payload: dict) -> dict:
        url = f"{self.base_url}/chat/completions"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        last_error = ""
        for attempt in range(1, self.max_retries + 1):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:500]
                last_error = f"HTTP {exc.code}: {detail}"
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(2 ** attempt)
                    continue
                raise LLMError(last_error) from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = f"Network error: {exc}"
                if attempt < self.max_retries:
                    time.sleep(2 ** attempt)
                    continue
                raise LLMError(last_error) from exc
        raise LLMError(last_error or "Unknown LLM error")

    # -------------------------------------------------------------------- public
    def chat(
        self,
        messages: list[dict],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict | None = None,
        purpose: str = "generic",
    ) -> str:
        """Return the assistant text for a chat completion (cached when identical)."""
        payload = self._build_payload(messages, temperature, max_tokens, response_format)
        key = self._cache_key(payload)
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                with self._lock:
                    self.usage.cache_hits += 1
                self._local.calls = int(getattr(self._local, "calls", 0)) + 1
                return cached["text"]
            except Exception:  # corrupted cache entry -> fall through and re-request
                pass

        if not self.api_key:
            raise LLMError(
                "DEEPSEEK_API_KEY is not set. Copy .env.example to .env and fill in your key."
            )
        data = self._request(payload)
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected API response: {str(data)[:300]}") from exc
        usage = data.get("usage") or {}

        tmp_file = cache_file.with_suffix(f".{threading.get_ident()}.tmp")
        tmp_file.write_text(
            json.dumps(
                {"text": text, "usage": usage, "purpose": purpose, "model": self.model},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        os.replace(tmp_file, cache_file)
        with self._lock:
            self.usage.api_calls += 1
            self.usage.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            self.usage.completion_tokens += int(usage.get("completion_tokens") or 0)
            self._log_usage(purpose, key, usage)
        self._local.calls = int(getattr(self._local, "calls", 0)) + 1
        return text

    def chat_json(
        self,
        messages: list[dict],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        purpose: str = "generic",
    ) -> dict:
        """Like `chat`, but requests JSON output and parses it into a dict."""
        text = self.chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            purpose=purpose,
        )
        return parse_json_object(text)
