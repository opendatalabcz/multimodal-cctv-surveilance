"""Vision calls for the Azure OpenAI deployments and the OpenRouter models."""

from __future__ import annotations

import base64
import email.utils
import json
import math
import os
import random
import threading
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

from eval.cost import cost_usd
from eval.prompt import parse_state_json, prompt_id, repair_prompt

# gpt-4o uses Chat Completions. The GPT-5.6 and GPT-6 deployments use the Responses
# API. Gemma and Qwen are served by OpenRouter over chat completions.
_TRANSPORT = {
    "gpt-4o": "chat_completions",
    "gpt-5.6-luna": "responses",
    "gpt-6-luna": "responses",
    "gpt-6.1-terra": "responses",
    "gpt-6.2-sol": "responses",
    "gpt-6-astra": "responses",
    "google/gemma-4-31b-it": "openrouter",
    "qwen/qwen3.8-flash": "openrouter",
}
KNOWN_MODELS = frozenset(_TRANSPORT)
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
# Reasoning models on OpenRouter can spend the 800-token budget used for gpt-4o
# before writing any text, so the OpenRouter budget matches the Responses one.
OPENROUTER_MAX_TOKENS = 8000
_RETRY_STATUSES = {429, 500, 502, 503, 504}
_MAX_RETRIES = 5


def is_openrouter(model: str) -> bool:
    return _TRANSPORT.get(model) == "openrouter"


def openrouter_key() -> str | None:
    """Read after the .env file is loaded. OPENROUTER_API_KEY is the documented name."""
    return os.getenv("OPENROUTER_API_KEY") or os.getenv("OPEN_ROUTER_API_KEY") or None


class AzureVisionClient:
    def __init__(
        self,
        project_root: Path,
        cache_dir: Path,
        timeout_s: int = 180,
        *,
        prompt_text: str,
        examples: list[tuple[Path, str]] | None = None,
        few_shot_id: str | None = None,
        input_fingerprint: str | None = None,
        request_semaphore: threading.BoundedSemaphore | None = None,
        request_gate=None,
        model_semaphores: dict[str, threading.BoundedSemaphore] | None = None,
    ) -> None:
        load_dotenv(project_root / ".env")
        api_key = os.getenv("AZURE_OPENAI_API_KEY")
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        if not api_key or not endpoint:
            raise RuntimeError("AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT are required")
        base = endpoint.rstrip("/")
        if not base.endswith("/openai/v1"):
            base += "/openai/v1"
        self.api_key = api_key
        self.openrouter_api_key = openrouter_key()
        self.chat_url = f"{base}/chat/completions"
        self.responses_url = f"{base}/responses"
        self.timeout_s = timeout_s
        self.cache_dir = cache_dir
        self.prompt_text = prompt_text
        self.prompt_id = prompt_id(prompt_text)
        self.examples = examples or []
        self.few_shot_id = few_shot_id if self.examples else None
        self.input_fingerprint = input_fingerprint
        self.api_calls: dict[str, int] = {}
        self.cache_hits: dict[str, int] = {}
        self.spend_usd: dict[str, float] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        self.request_semaphore = request_semaphore
        self.request_gate = request_gate
        self.model_semaphores = model_semaphores or {}

    def predict(self, *, model: str, image_path: Path, frame_id: str, interval_seconds: int, video: str, timestamp_s: int) -> dict:
        if model not in _TRANSPORT:
            raise ValueError(f"Unknown model {model}")
        key = f"{model}:{interval_seconds}:{self.prompt_id}:{frame_id}"
        with self._lock(key):
            cached = self._read_cache(model, interval_seconds, frame_id)
            if cached is not None:
                cached["cache_hit"] = True
                cached["uncached_latency_ms"] = cached.get("latency_ms")
                cached["latency_ms"] = 0.0
                self.cache_hits[model] = self.cache_hits.get(model, 0) + 1
                return cached
            result = self._predict_uncached(model, image_path)
            result.update(
                {
                    "model": model,
                    "frame_id": frame_id,
                    "interval_seconds": interval_seconds,
                    "video": video,
                    "timestamp_s": timestamp_s,
                    "cache_hit": False,
                    "example_images": [path.name for path, _caption in self.examples],
                }
            )
            if result.get("usage"):
                self.api_calls[model] = self.api_calls.get(model, 0) + 1
                priced = cost_usd(model, result["usage"])
                if priced is not None:
                    self.spend_usd[model] = round(self.spend_usd.get(model, 0.0) + priced["total"], 6)
            # Keep transport failures out of the cache so a later run can retry them.
            if result.get("raw_response") or result.get("repair_raw_response"):
                self._write_cache(result)
            return result

    def _predict_uncached(self, model: str, image_path: Path) -> dict:
        started_at = time.perf_counter()
        with ExitStack() as stack:
            model_semaphores = getattr(self, "model_semaphores", None) or {}
            model_semaphore = model_semaphores.get(model)
            request_semaphore = getattr(self, "request_semaphore", None)
            request_gate = getattr(self, "request_gate", None)
            if model_semaphore is not None:
                stack.enter_context(model_semaphore)
            if request_semaphore is not None:
                stack.enter_context(request_semaphore)
            if request_gate is not None:
                stack.enter_context(request_gate)
            try:
                raw, usage, error = self._call(model, image_path, self.prompt_text)
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - started_at) * 1000
                return _empty_result(str(exc), latency_ms=elapsed_ms)
            parsed = parse_state_json(raw) if raw else None
            repair_raw = None
            if parsed is None and error is None:
                try:
                    repair_raw, repair_usage, error = self._call(model, image_path, repair_prompt(raw or ""))
                except Exception as exc:
                    elapsed_ms = (time.perf_counter() - started_at) * 1000
                    return _empty_result(str(exc), raw_response=raw, usage=usage, latency_ms=elapsed_ms)
                if repair_usage:
                    usage = _add_usage(usage, repair_usage)
                parsed = parse_state_json(repair_raw) if repair_raw else None
        elapsed_ms = (time.perf_counter() - started_at) * 1000
        record = {
            "parse_ok": parsed is not None,
            "parsed": parsed,
            "raw_response": raw,
            "repair_raw_response": repair_raw,
            "usage": usage,
            "error": error,
            "latency_ms": round(elapsed_ms, 3),
        }
        return record

    def _call(self, model: str, image_path: Path, prompt: str) -> tuple[str | None, dict, str | None]:
        query_url = _data_url(image_path)
        example_parts = [(_data_url(path), caption) for path, caption in self.examples]
        transport = _TRANSPORT[model]
        if transport == "chat_completions":
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": _chat_content(prompt, example_parts, query_url)}],
                "max_completion_tokens": 800,
            }
            url = self.chat_url
            headers = self._azure_headers()
        elif transport == "openrouter":
            if not self.openrouter_api_key:
                raise RuntimeError("OPENROUTER_API_KEY (or OPEN_ROUTER_API_KEY) is required for " + model)
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": _chat_content(prompt, example_parts, query_url)}],
                "max_tokens": OPENROUTER_MAX_TOKENS,
            }
            url = OPENROUTER_CHAT_URL
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.openrouter_api_key}",
            }
        else:
            payload = {
                "model": model,
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": _responses_content(prompt, example_parts, query_url),
                    }
                ],
                "max_output_tokens": 8000,
                "reasoning": {"effort": "medium"},
            }
            url = self.responses_url
            headers = self._azure_headers()
        body, error = self._post(
            url,
            payload,
            headers,
            on_throttle=getattr(getattr(self, "request_gate", None), "throttle", None),
        )
        if body is None:
            return None, {}, error
        style = "responses" if transport == "responses" else "chat_completions"
        text = _message_text(body, style)
        return text, body.get("usage") or {}, None if text else "Model returned no text"

    def _azure_headers(self) -> dict[str, str]:
        return {"Content-Type": "application/json", "api-key": self.api_key}

    def _post(
        self,
        url: str,
        payload: dict,
        headers: dict[str, str],
        on_throttle=None,
    ) -> tuple[dict | None, str | None]:
        delay = 2.0
        last_error = "request failed"
        for attempt in range(_MAX_RETRIES):
            retry_after_s = None
            try:
                response = requests.post(url, headers=headers, json=payload, timeout=self.timeout_s)
            except requests.RequestException as exc:
                last_error = str(exc)
            else:
                if response.status_code in _RETRY_STATUSES:
                    last_error = f"{response.status_code} {(response.text or '')[:300]}"
                    retry_after_s = _retry_after_seconds(response.headers.get("Retry-After"))
                    if response.status_code in {429, 502, 503, 504} and on_throttle is not None:
                        on_throttle()
                elif not response.ok:
                    return None, f"{response.status_code} {(response.text or '')[:500]}"
                else:
                    return response.json(), None
            if attempt + 1 < _MAX_RETRIES:
                time.sleep(_retry_delay(retry_after_s, delay))
                delay = min(delay * 2, 30)
        return None, last_error

    def _lock(self, key: str) -> threading.Lock:
        with self._locks_guard:
            if key not in self._locks:
                self._locks[key] = threading.Lock()
            return self._locks[key]

    def _cache_file(self, model: str, interval_seconds: int, frame_id: str) -> Path:
        folder = f"interval-{interval_seconds}-{self.prompt_id}"
        if self.input_fingerprint:
            folder += f"-data-{self.input_fingerprint}"
        if self.few_shot_id:
            folder += f"-fs-{self.few_shot_id}"
        return self.cache_dir / model / folder / f"{frame_id}.json"

    def _read_cache(self, model: str, interval_seconds: int, frame_id: str) -> dict | None:
        path = self._cache_file(model, interval_seconds, frame_id)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def _write_cache(self, record: dict) -> None:
        path = self._cache_file(record["model"], record["interval_seconds"], record["frame_id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
        temporary.replace(path)


def _retry_after_seconds(value: str | None, *, now: datetime | None = None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            retry_at = email.utils.parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        current_time = now or datetime.now(timezone.utc)
        seconds = (retry_at - current_time).total_seconds()
    if not math.isfinite(seconds):
        return None
    return max(0.0, seconds)


def _retry_delay(retry_after_s: float | None, backoff_s: float) -> float:
    if retry_after_s is not None:
        return retry_after_s + random.uniform(0.0, 1.0)
    return random.uniform(0.0, backoff_s)


def _empty_result(
    error: str,
    raw_response: str | None = None,
    usage: dict | None = None,
    latency_ms: float | None = None,
) -> dict:
    return {
        "parse_ok": False,
        "parsed": None,
        "raw_response": raw_response,
        "repair_raw_response": None,
        "usage": usage or {},
        "error": error,
        "latency_ms": round(latency_ms, 3) if latency_ms is not None else None,
    }


def _data_url(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _chat_content(prompt: str, examples: list[tuple[str, str]], query_url: str) -> list[dict]:
    parts: list[dict] = [{"type": "text", "text": prompt}]
    for data_url, caption in examples:
        parts.append({"type": "text", "text": caption})
        parts.append({"type": "image_url", "image_url": {"url": data_url, "detail": "high"}})
    if examples:
        parts.append({"type": "text", "text": "Judge this frame. Use the examples only as a guide."})
    parts.append({"type": "image_url", "image_url": {"url": query_url, "detail": "high"}})
    return parts


def _responses_content(prompt: str, examples: list[tuple[str, str]], query_url: str) -> list[dict]:
    parts: list[dict] = [{"type": "input_text", "text": prompt}]
    for data_url, caption in examples:
        parts.append({"type": "input_text", "text": caption})
        parts.append({"type": "input_image", "image_url": data_url, "detail": "high"})
    if examples:
        parts.append({"type": "input_text", "text": "Judge this frame. Use the examples only as a guide."})
    parts.append({"type": "input_image", "image_url": query_url, "detail": "high"})
    return parts


def _message_text(body: dict, transport: str) -> str:
    if transport == "chat_completions":
        content = body["choices"][0]["message"].get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") in {"text", "output_text"}
            )
        return ""
    if isinstance(body.get("output_text"), str) and body["output_text"]:
        return body["output_text"]
    chunks: list[str] = []
    for item in body.get("output") or []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for part in item.get("content") or []:
            if isinstance(part, dict) and part.get("type") == "output_text":
                chunks.append(part.get("text") or "")
    return "\n".join(chunk for chunk in chunks if chunk)


def _add_usage(first: dict, second: dict) -> dict:
    combined = dict(first)
    for key, value in second.items():
        if isinstance(value, (int, float)) and isinstance(combined.get(key), (int, float)):
            combined[key] = combined[key] + value
        elif key not in combined:
            combined[key] = value
    return combined
