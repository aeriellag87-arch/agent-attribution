"""Model discovery and capability detection.

Availability is *probed*, never assumed from a static list: a model is usable only
if a minimal chat request succeeds. (Example: glm-4.6:cloud is still listed by the
local server but returns HTTP 410 "retired".)
"""
from __future__ import annotations

import json
import subprocess
import time
from dataclasses import asdict, dataclass, field

import httpx

from gurrthspracht.inference.base import CLOUD_HOST, DEFAULT_LOCAL_HOST, is_cloud_tag
from gurrthspracht.inference.ollama_cloud import cloud_key_available


@dataclass
class ModelInfo:
    name: str
    source: str                       # local | cloud_via_local | cloud_direct
    digest: str | None = None
    family: str | None = None
    parameter_size: str | None = None
    quantization: str | None = None
    context_length: int | None = None
    capabilities: list[str] = field(default_factory=list)
    remote_model: str | None = None
    size_bytes: int | None = None
    probe_ok: bool | None = None
    probe_error: str | None = None
    probe_latency_s: float | None = None

    def to_dict(self):
        return asdict(self)


def list_local(host: str = DEFAULT_LOCAL_HOST) -> list[ModelInfo]:
    r = httpx.get(f"{host}/api/tags", timeout=10)
    r.raise_for_status()
    out = []
    for m in r.json().get("models", []):
        d = m.get("details", {}) or {}
        out.append(ModelInfo(
            name=m["name"], source="cloud_via_local" if (m.get("remote_host") or is_cloud_tag(m["name"])) else "local",
            digest=m.get("digest"), family=d.get("family") or None, parameter_size=d.get("parameter_size"),
            quantization=d.get("quantization_level"), context_length=d.get("context_length"),
            capabilities=m.get("capabilities") or [], remote_model=m.get("remote_model"), size_bytes=m.get("size"),
        ))
    return out


def list_cloud_catalogue() -> list[str]:
    """Public catalogue of cloud model names (does not imply this account can run them)."""
    try:
        r = httpx.get(f"{CLOUD_HOST}/api/tags", timeout=15)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return []


def cloud_tag_for(catalogue_name: str) -> str:
    """Map a catalogue name to the tag used through a signed-in local Ollama."""
    return f"{catalogue_name}-cloud" if ":" in catalogue_name else f"{catalogue_name}:cloud"


def probe(model: str, host: str = DEFAULT_LOCAL_HOST, timeout: float = 120) -> tuple[bool, str | None, float]:
    t0 = time.perf_counter()
    try:
        r = httpx.post(f"{host}/api/chat", timeout=timeout, json={
            "model": model, "stream": False, "messages": [{"role": "user", "content": "Reply with the word OK."}],
            "options": {"num_predict": 64},
        })
        dt = time.perf_counter() - t0
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}: {r.text[:200]}", dt
        return True, None, dt
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"[:200], time.perf_counter() - t0


def embedding_models(models: list[ModelInfo]) -> list[ModelInfo]:
    return [m for m in models if "embedding" in m.capabilities]


def chat_models(models: list[ModelInfo]) -> list[ModelInfo]:
    return [m for m in models if "completion" in m.capabilities]


def port_listeners(port: int = 11434) -> list[str]:
    try:
        out = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"], capture_output=True, text=True, timeout=5)
        return [l for l in out.stdout.splitlines()[1:] if l.strip()]
    except Exception:
        return []


def supports_structured_output(model: ModelInfo) -> str:
    """Decoder-constrained JSON is a local llama.cpp grammar feature; for cloud tags it is unverified."""
    return "local-grammar" if model.source == "local" else "unverified"


def discover(host: str = DEFAULT_LOCAL_HOST, probe_models: bool = True, extra_cloud: list[str] | None = None) -> dict:
    models = list_local(host)
    names = {m.name for m in models}
    for tag in extra_cloud or []:
        if tag not in names:
            models.append(ModelInfo(name=tag, source="cloud_via_local"))
    if probe_models:
        for m in chat_models(models) + [m for m in models if not m.capabilities]:
            ok, err, dt = probe(m.name, host)
            m.probe_ok, m.probe_error, m.probe_latency_s = ok, err, round(dt, 3)
    return {
        "host": host,
        "listeners_11434": port_listeners(),
        "cloud_direct_key_present": cloud_key_available(),
        "cloud_catalogue": list_cloud_catalogue(),
        "models": [m.to_dict() for m in models],
    }


if __name__ == "__main__":
    print(json.dumps(discover(), indent=2))
