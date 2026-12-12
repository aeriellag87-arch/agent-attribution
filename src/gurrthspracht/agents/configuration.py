"""Versioned, hashable frozen-agent configurations."""
from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, Field

RetrievalStrategy = Literal["none", "exact", "approximate", "keyword", "hybrid", "mmr",
                            "metadata_filter", "recency", "fixed_reference"]
ContextAssembly = Literal["relevance", "chronological", "reverse_chronological", "random",
                          "semantic_group", "fixed"]


class SamplingConfig(BaseModel):
    temperature: float = 0.7
    top_p: float | None = None
    num_predict: int = 512
    num_ctx: int = 4096
    think: bool | str | None = None


class AgentConfig(BaseModel):
    """A frozen agent. ``config_hash`` covers every field except ``name``/``notes``."""
    config_version: str = "agent-config-1.0"
    name: str
    model: str
    model_revision: str | None = None          # digest when known
    backend: Literal["local", "cloud_via_local", "cloud_direct", "openrouter"] = "local"
    provider_only: list[str] | None = None      # OpenRouter provider pinning (inference-environment axis)
    system_prompt_family: str = "neutral"
    system_prompt_variant: int = 0
    embedding_model: str | None = None
    vector_store: Literal["none", "inmemory", "numpy", "chroma", "faiss", "qdrant"] = "none"
    retrieval: RetrievalStrategy = "none"
    retrieval_k: int = 4
    context_assembly: ContextAssembly = "relevance"
    memory_state: str = "empty"
    memory_namespace: str | None = None
    history_policy: Literal["none", "last_n"] = "none"
    output_mode: Literal["prompt", "decoder_json", "decoder_schema"] = "prompt"
    postprocess: Literal["none", "canonicalize", "shuffle_keys"] = "none"   # evasion / negative controls
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    notes: str = ""

    def config_hash(self) -> str:
        d = self.model_dump(exclude={"name", "notes"})
        # fields added after v1.0 are excluded while unset, keeping earlier hashes stable
        for k in ("provider_only",):
            if d.get(k) is None:
                d.pop(k, None)
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]
