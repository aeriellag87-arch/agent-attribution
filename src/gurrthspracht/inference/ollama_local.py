"""Local Ollama (and Ollama-Cloud-through-local) inference via LangChain ChatOllama.

Raw visible content is accumulated chunk-by-chunk exactly as streamed; no parser,
Pydantic model or JSON round-trip touches it before it is recorded. Streaming chunk
arrival times are *client-side chunk* timings, not verified token boundaries.
"""
from __future__ import annotations

import time

from langchain_core.messages import AIMessageChunk, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from gurrthspracht.inference.base import (
    DEFAULT_LOCAL_HOST, OLLAMA_META_KEYS, InferenceRequest, InferenceResult, is_cloud_tag,
)


def _to_lc(messages):
    out = []
    for m in messages:
        out.append(SystemMessage(m["content"]) if m["role"] == "system" else HumanMessage(m["content"]))
    return out


def build_chat_model(req: InferenceRequest, host: str = DEFAULT_LOCAL_HOST) -> ChatOllama:
    kwargs = dict(
        model=req.model, base_url=host, temperature=req.temperature, num_predict=req.num_predict,
        num_ctx=req.num_ctx, keep_alive=req.keep_alive, validate_model_on_init=False,
    )
    if req.seed is not None:
        kwargs["seed"] = req.seed
    if req.top_p is not None:
        kwargs["top_p"] = req.top_p
    if req.think is not None:
        kwargs["reasoning"] = req.think
    if req.format is not None:
        kwargs["format"] = req.format
    return ChatOllama(**kwargs)


def run_local(req: InferenceRequest, host: str = DEFAULT_LOCAL_HOST) -> InferenceResult:
    llm = build_chat_model(req, host)
    backend = "cloud_via_local" if is_cloud_tag(req.model) else "local"
    t0 = time.perf_counter()
    text_parts: list[str] = []
    think_parts: list[str] = []
    chunk_times: list[float] = []
    chunk_chars: list[int] = []
    first_chunk = first_content = None
    agg: AIMessageChunk | None = None
    n = 0
    try:
        for ch in llm.stream(_to_lc(req.messages)):
            t = time.perf_counter() - t0
            n += 1
            if first_chunk is None:
                first_chunk = t
            agg = ch if agg is None else agg + ch
            c = ch.content if isinstance(ch.content, str) else ""
            r = ch.additional_kwargs.get("reasoning_content", "") or ""
            if r:
                think_parts.append(r)
            if c:
                if first_content is None:
                    first_content = t
                chunk_times.append(t)
                text_parts.append(c)
                chunk_chars.append(len(c))
    except Exception as e:  # recorded, never silently retried here
        return InferenceResult(raw_text="".join(text_parts), thinking_text="".join(think_parts), ok=False,
                               error=f"{type(e).__name__}: {e}"[:500], backend=backend,
                               request_duration_s=time.perf_counter() - t0, n_chunks=n)
    meta = dict(agg.response_metadata) if agg is not None else {}
    server = {k: meta.get(k) for k in OLLAMA_META_KEYS}
    server["model_name"] = meta.get("model_name")
    raw = "".join(text_parts)
    return InferenceResult(
        raw_text=raw, thinking_text="".join(think_parts), backend=backend, server=server,
        request_duration_s=time.perf_counter() - t0, time_to_first_content_s=first_content,
        time_to_first_chunk_s=first_chunk, chunk_times_s=chunk_times, chunk_chars=chunk_chars, n_chunks=n,
        response_bytes=len(raw.encode()),
    )
