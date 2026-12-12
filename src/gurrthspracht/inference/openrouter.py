"""OpenRouter (OpenAI-compatible gateway) adapter.

* Key from OPENROUTER_API_KEY (never logged or stored in records).
* Streams SSE; raw visible content is concatenated exactly as received.
* Records the upstream ``provider`` that served the request (inference-environment
  attribution axis) and the billed ``cost`` (USD) for hard budget enforcement.
* Optional provider pinning (``provider_only``) to compare one model across providers.
"""
from __future__ import annotations

import json
import os
import time

import httpx

from gurrthspracht.inference.base import InferenceRequest, InferenceResult

OPENROUTER_URL = "https://openrouter.ai/api/v1"


def openrouter_key_available() -> bool:
    return bool(os.environ.get("OPENROUTER_API_KEY"))


def _headers() -> dict:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY not set")
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
            "X-Title": "Gurrthspracht attribution lab"}


def key_status() -> dict:
    r = httpx.get(f"{OPENROUTER_URL}/key", headers=_headers(), timeout=20)
    r.raise_for_status()
    d = r.json().get("data", {})
    return {k: d.get(k) for k in ("limit", "usage", "limit_remaining")}


def run_openrouter(req: InferenceRequest, provider_only: list[str] | None = None) -> InferenceResult:
    body: dict = {
        "model": req.model, "messages": req.messages, "stream": True, "temperature": req.temperature,
        "max_tokens": req.num_predict, "usage": {"include": True},
    }
    if req.seed is not None:
        body["seed"] = req.seed % (2**31)
    if req.top_p is not None:
        body["top_p"] = req.top_p
    if req.think is False:
        body["reasoning"] = {"enabled": False}
    elif isinstance(req.think, str):
        body["reasoning"] = {"effort": req.think}
    if req.format == "json" or isinstance(req.format, dict):
        body["response_format"] = {"type": "json_object"} if req.format == "json" else {
            "type": "json_schema", "json_schema": {"name": "frame", "schema": req.format, "strict": True}}
    if provider_only:
        body["provider"] = {"only": provider_only, "allow_fallbacks": False}

    t0 = time.perf_counter()
    text, think, times, lens = [], [], [], []
    first_chunk = first_content = None
    usage, provider, model_served, finish = {}, None, None, None
    n = 0
    try:
        with httpx.stream("POST", f"{OPENROUTER_URL}/chat/completions", headers=_headers(), json=body,
                          timeout=httpx.Timeout(180, connect=20)) as r:
            if r.status_code != 200:
                err = r.read().decode()[:300]
                return InferenceResult(raw_text="", ok=False, error=f"HTTP {r.status_code}: {err}", backend="openrouter",
                                       request_duration_s=time.perf_counter() - t0)
            for line in r.iter_lines():
                if not line.startswith("data: "):
                    continue  # SSE comments such as ": OPENROUTER PROCESSING"
                data = line[6:]
                if data.strip() == "[DONE]":
                    break
                t = time.perf_counter() - t0
                n += 1
                first_chunk = first_chunk if first_chunk is not None else t
                ch = json.loads(data)
                if "error" in ch:
                    return InferenceResult(raw_text="".join(text), ok=False, error=f"stream error: {str(ch['error'])[:300]}",
                                           backend="openrouter", request_duration_s=t)
                provider = ch.get("provider", provider)
                model_served = ch.get("model", model_served)
                if ch.get("usage"):
                    usage = ch["usage"]
                for choice in ch.get("choices", []):
                    delta = choice.get("delta", {}) or {}
                    if delta.get("reasoning"):
                        think.append(delta["reasoning"])
                    c = delta.get("content")
                    if c:
                        first_content = first_content if first_content is not None else t
                        times.append(t)
                        text.append(c)
                        lens.append(len(text[-1]))
                    finish = choice.get("finish_reason") or finish
    except Exception as e:
        return InferenceResult(raw_text="".join(text), ok=False, error=f"{type(e).__name__}: {e}"[:500],
                               backend="openrouter", request_duration_s=time.perf_counter() - t0, n_chunks=n)
    raw = "".join(text)
    server = {
        "model": model_served, "provider": provider, "done_reason": finish,
        "prompt_eval_count": usage.get("prompt_tokens"), "eval_count": usage.get("completion_tokens"),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "cost_usd": usage.get("cost"),
        # durations are not reported by OpenRouter: recorded as unavailable, never estimated
        "total_duration": None, "eval_duration": None, "prompt_eval_duration": None, "load_duration": None,
    }
    return InferenceResult(raw_text=raw, thinking_text="".join(think), backend="openrouter", server=server,
                           request_duration_s=time.perf_counter() - t0, time_to_first_content_s=first_content,
                           time_to_first_chunk_s=first_chunk, chunk_times_s=times, chunk_chars=lens, n_chunks=n,
                           response_bytes=len(raw.encode()))
