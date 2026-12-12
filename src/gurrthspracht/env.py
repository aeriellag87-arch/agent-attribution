"""Minimal .env loader. Values are placed in os.environ only; never printed or recorded."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_env(path: Path | None = None) -> None:
    p = path or PROJECT_ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


SECRET_KEYS = ("OLLAMA_API_KEY", "OPENROUTER_API_KEY")


def redact(text: str) -> str:
    for k in SECRET_KEYS:
        v = os.environ.get(k)
        if v:
            text = text.replace(v, "<redacted>")
    return text
