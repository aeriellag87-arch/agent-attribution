"""Context assembly strategies: how retrieved documents are ordered in the prompt."""
from __future__ import annotations

import random


def assemble(docs: list[dict], strategy: str, rng: random.Random) -> tuple[str, list[str]]:
    if not docs:
        return "", []
    d = list(docs)
    if strategy == "relevance":
        d.sort(key=lambda x: x["rank"])
    elif strategy == "chronological":
        d.sort(key=lambda x: x["meta"].get("timestamp", 0))
    elif strategy == "reverse_chronological":
        d.sort(key=lambda x: -x["meta"].get("timestamp", 0))
    elif strategy == "random":
        rng.shuffle(d)
    elif strategy == "semantic_group":
        d.sort(key=lambda x: (x["meta"].get("group", ""), x["rank"]))
    elif strategy == "fixed":
        d.sort(key=lambda x: x["doc_id"])
    else:
        raise ValueError(strategy)
    text = "\n".join(f"[{i + 1}] {x['text']}" for i, x in enumerate(d))
    return text, [x["doc_id"] for x in d]
