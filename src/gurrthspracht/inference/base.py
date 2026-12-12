"""Common inference types shared by local, cloud-via-local and direct-cloud adapters."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Any

# NOTE: on the development machine a Docker process holds 127.0.0.1:11434 and the
# native Ollama listens on IPv6 *:11434. We therefore default to the IPv6 loopback;
# override with GURR_OLLAMA_HOST. `gurrthspracht doctor` reports listener conflicts.
DEFAULT_LOCAL_HOST = os.environ.get("GURR_OLLAMA_HOST", "http://[::1]:11434")
CLOUD_HOST = "https://ollama.com"

OLLAMA_META_KEYS = (
    "model", "created_at", "done", "done_reason", "total_duration", "load_duration",
    "prompt_eval_count", "prompt_eval_duration", "prompt_eval_cached_count",
    "eval_count", "eval_duration",
)


@dataclass
class InferenceRequest:
    model: str
    messages: list[dict[str, str]]         # [{"role": "system"|"user", "content": ...}]
    temperature: float = 0.7
    top_p: float | None = None
    seed: int | None = None
    num_predict: int = 512
    num_ctx: int = 4096
    think: bool | str | None = None        # None = model default
    format: Any = None                     # None | "json" | JSON-schema dict (decoder-constrained)
    keep_alive: str | int | None = "5m"


@dataclass
class InferenceResult:
    raw_text: str                          # exact concatenated visible content, never modified
    thinking_text: str = ""
    ok: bool = True
    error: str | None = None
    backend: str = ""                      # local | cloud_via_local | cloud_direct
    # server-reported metadata (None when not provided by the backend)
    server: dict[str, Any] = field(default_factory=dict)
    # client-side measurements
    request_duration_s: float | None = None
    time_to_first_content_s: float | None = None
    time_to_first_chunk_s: float | None = None
    chunk_times_s: list[float] = field(default_factory=list)   # arrival times of visible-content chunks
    chunk_chars: list[int] = field(default_factory=list)       # characters per visible-content chunk (same index)
    n_chunks: int = 0
    response_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_cloud_tag(model: str) -> bool:
    return model.endswith("-cloud") or model.endswith(":cloud")
