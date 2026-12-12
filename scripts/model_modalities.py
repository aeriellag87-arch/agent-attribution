"""Record each Stage A model's input modalities from provider metadata (never from memory).

  OpenRouter: GET /api/v1/models -> architecture.input_modalities
  Ollama (local and cloud tags via the local server): POST /api/show -> capabilities

Writes experiments/model_modalities.json with the source of every label. Models whose
provider reports nothing are labelled "unknown" and excluded from modality analyses.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import yaml

sys.path.insert(0, "src")
from gurrthspracht.benchmark.generator import CANARY  # noqa: E402
from gurrthspracht.env import load_env  # noqa: E402
from gurrthspracht.inference.base import DEFAULT_LOCAL_HOST  # noqa: E402

load_env()
agents = [a for a in yaml.safe_load(Path("configs/stage_a.yaml").read_text())["agents"]
          if a.get("system_prompt_family", "neutral") == "neutral"]
out: dict = {"canary": CANARY, "models": {}}
try:
    orm = {m["id"]: m for m in httpx.get("https://openrouter.ai/api/v1/models", timeout=30).json()["data"]}
except Exception as e:  # recorded, not guessed
    orm = {}
    out["openrouter_error"] = str(e)[:200]
for a in agents:
    name, model, backend = a["name"], a["model"], a["backend"]
    rec: dict = {"model": model, "backend": backend}
    if backend == "openrouter":
        m = orm.get(model)
        if m:
            arch = m.get("architecture") or {}
            rec.update({"input_modalities": arch.get("input_modalities"), "output_modalities": arch.get("output_modalities"),
                        "source": "openrouter /api/v1/models architecture.input_modalities"})
    else:
        try:
            r = httpx.post(f"{DEFAULT_LOCAL_HOST}/api/show", json={"model": model}, timeout=30).json()
            caps = r.get("capabilities")
            if caps is not None:
                mods = ["text"] + [c for c in caps if c in ("vision", "audio", "image", "video")]
                rec.update({"capabilities": caps, "input_modalities": ["image" if c == "vision" else c for c in mods],
                            "source": "ollama /api/show capabilities"})
        except Exception as e:
            rec["error"] = str(e)[:200]
    mods = rec.get("input_modalities")
    rec["modality_class"] = ("unknown" if not mods else
                             "text+image+audio" if ("audio" in mods and "image" in mods) else
                             "text+image" if "image" in mods else "text" if mods == ["text"] else "+".join(sorted(mods)))
    out["models"][name] = rec
    print(f"{name:28s} {rec['modality_class']:18s} {rec.get('source', rec.get('error', ''))}")
Path("experiments/model_modalities.json").write_text(json.dumps(out, indent=1))
