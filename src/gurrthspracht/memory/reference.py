"""NumPy exact-search reference backend + BM25 keyword index."""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np


class NumpyStore:
    name = "numpy"

    def __init__(self, embeddings):
        self.e = embeddings
        self.ids: list[str] = []
        self.M: np.ndarray | None = None

    def add(self, docs: list[dict]):
        self.ids = [d["doc_id"] for d in docs]
        M = self.e.embed([d["text"] for d in docs])
        self.M = M / np.linalg.norm(M, axis=1, keepdims=True)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        q = np.asarray(self.e.embed([query])[0])
        q = q / np.linalg.norm(q)
        s = self.M @ q
        idx = np.argsort(-s, kind="stable")[:k]
        return [(self.ids[i], float(s[i])) for i in idx]

    def vectors(self):
        return self.M


TOK = re.compile(r"[a-zA-Z]+")


class BM25:
    def __init__(self, docs: list[dict], k1: float = 1.5, b: float = 0.75):
        self.ids = [d["doc_id"] for d in docs]
        self.toks = [[t.lower() for t in TOK.findall(d["text"])] for d in docs]
        self.df = Counter(t for ts in self.toks for t in set(ts))
        self.N = len(docs)
        self.avg = np.mean([len(t) for t in self.toks]) if docs else 0
        self.k1, self.b = k1, b

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        q = [t.lower() for t in TOK.findall(query)]
        # sub-word match for agglutinative Gurrthspracht words: a doc term matches a query
        # term if the query token starts with it (root + suffixes)
        scores = []
        for i, ts in enumerate(self.toks):
            tf = Counter(ts)
            s = 0.0
            for qt in q:
                for t in tf:
                    if len(t) >= 3 and qt.startswith(t):
                        idf = math.log(1 + (self.N - self.df[t] + 0.5) / (self.df[t] + 0.5))
                        s += idf * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * len(ts) / self.avg))
            scores.append(s)
        idx = np.argsort(-np.array(scores), kind="stable")[:k]
        return [(self.ids[i], float(scores[i])) for i in idx]
