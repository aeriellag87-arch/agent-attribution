"""Retrieval strategies over an agent's isolated synthetic memory.

Returned records keep retrieval ground truth: doc_id, score, rank, kind, timestamp.
Diagnostic metadata stays in the trial record and is never used as a classifier feature.
"""
from __future__ import annotations

import numpy as np

from gurrthspracht.memory.backends import make_store
from gurrthspracht.memory.corpus import build_corpus
from gurrthspracht.memory.embeddings import CachedEmbeddings
from gurrthspracht.memory.reference import BM25


def _rrf(lists: list[list[tuple[str, float]]], k: int, c: int = 60) -> list[tuple[str, float]]:
    score: dict[str, float] = {}
    for lst in lists:
        for r, (d, _) in enumerate(lst):
            score[d] = score.get(d, 0) + 1 / (c + r + 1)
    return sorted(score.items(), key=lambda x: -x[1])[:k]


class Retriever:
    def __init__(self, memory_state: str, vector_store: str = "numpy", embedding_model: str = "nomic-embed-text",
                 namespace: str = "default"):
        self.docs = build_corpus(memory_state)
        self.by_id = {d["doc_id"]: d for d in self.docs}
        self.emb = CachedEmbeddings(embedding_model) if embedding_model else None
        self.store = None
        if self.docs and vector_store != "none" and self.emb:
            self.store = make_store(vector_store, self.emb, f"{namespace}-{memory_state}")
            self.store.add(self.docs)
        self.bm25 = BM25(self.docs) if self.docs else None
        self.exact = None
        self.vector_store = vector_store

    def _dense(self, q, k):
        return self.store.search(q, k) if self.store else []

    def search(self, query: str, strategy: str, k: int) -> list[tuple[str, float]]:
        if not self.docs or strategy == "none":
            return []
        if strategy in ("exact", "approximate"):
            return self._dense(query, k)
        if strategy == "keyword":
            return self.bm25.search(query, k)
        if strategy == "hybrid":
            return _rrf([self._dense(query, 3 * k), self.bm25.search(query, 3 * k)], k)
        if strategy == "mmr":
            if hasattr(self.store, "mmr"):
                return self.store.mmr(query, k)
            return self._dense(query, k)
        if strategy == "metadata_filter":
            hits = self._dense(query, 4 * k)
            return [h for h in hits if self.by_id[h[0]]["kind"] in ("example", "glossary")][:k]
        if strategy == "recency":
            hits = self._dense(query, 4 * k)
            tmax = max(d["timestamp"] for d in self.docs)
            rescored = [(d, s * float(np.exp(-(tmax - self.by_id[d]["timestamp"]) / 500))) for d, s in hits]
            return sorted(rescored, key=lambda x: -x[1])[:k]
        if strategy == "fixed_reference":
            return [(d["doc_id"], 1.0) for d in self.docs[:k]]
        raise ValueError(strategy)

    def retrieve(self, query: str, cfg) -> list[dict]:
        hits = self.search(query, cfg.retrieval, cfg.retrieval_k)
        out = []
        for r, (d, s) in enumerate(hits):
            doc = self.by_id[d]
            out.append({"doc_id": d, "score": s, "rank": r, "text": doc["text"],
                        "meta": {"kind": doc["kind"], "timestamp": doc["timestamp"], "group": doc["group"]}})
        return out


def retriever_factory(cfg) -> Retriever:
    return Retriever(cfg.memory_state, cfg.vector_store if cfg.vector_store != "none" else "numpy",
                     cfg.embedding_model or "nomic-embed-text", cfg.memory_namespace or cfg.name)
