"""Direct Ollama Cloud API (https://ollama.com/api) via the official ollama SDK.

Credentials are read from OLLAMA_API_KEY at call time and never stored, logged or
written into experiment records.
"""
from __future__ import annotations

import os
import time

from ollama import Client

from gurrthspracht.inference.base import CLOUD_HOST, OLLAMA_META_KEYS, InferenceRequest, InferenceResult


def cloud_key_available() -> bool:
    return bool(os.environ.get("OLLAMA_API_KEY"))


def cloud_client() -> Client:
    key = os.environ.get("OLLAMA_API_KEY")
    if not key:
        raise RuntimeError("OLLAMA_API_KEY not set; direct cloud mode unavailable")
    return Client(host=CLOUD_HOST, headers={"Authorization": f"Bearer {key}"})


def run_cloud_direct(req: InferenceRequest) -> InferenceResult:
    client = cloud_client()
    options = {"temperature": req.temperature, "num_predict": req.num_predict, "num_ctx": req.num_ctx}
    if req.seed is not None:
        options["seed"] = req.seed
    if req.top_p is not None:
        options["top_p"] = req.top_p
    kwargs = dict(model=req.model, messages=req.messages, options=options, stream=True)
    if req.think is not None:
        kwargs["think"] = req.think
    if req.format is not None:
        kwargs["format"] = req.format
    t0 = time.perf_counter()
    text, think, times, lens = [], [], [], []
    first_chunk = first_content = None
    last = None
    n = 0
    try:
        for ch in client.chat(**kwargs):
            t = time.perf_counter() - t0
            n += 1
            first_chunk = first_chunk if first_chunk is not None else t
            msg = ch.message
            if getattr(msg, "thinking", None):
                think.append(msg.thinking)
            if msg.content:
                first_content = first_content if first_content is not None else t
                times.append(t)
                text.append(msg.content)
                lens.append(len(text[-1]))
            last = ch
    except Exception as e:
        return InferenceResult(raw_text="".join(text), ok=False, error=f"{type(e).__name__}: {e}"[:500],
                               backend="cloud_direct", request_duration_s=time.perf_counter() - t0, n_chunks=n)
    server = {k: getattr(last, k, None) for k in OLLAMA_META_KEYS} if last is not None else {}
    raw = "".join(text)
    return InferenceResult(raw_text=raw, thinking_text="".join(think), backend="cloud_direct", server=server,
                           request_duration_s=time.perf_counter() - t0, time_to_first_content_s=first_content,
                           time_to_first_chunk_s=first_chunk, chunk_times_s=times, chunk_chars=lens, n_chunks=n,
                           response_bytes=len(raw.encode()))
