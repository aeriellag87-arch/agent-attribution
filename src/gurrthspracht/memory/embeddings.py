"""Ollama embeddings (langchain-ollama) with a local SQLite cache."""
from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

from gurrthspracht.inference.base import DEFAULT_LOCAL_HOST

CACHE = Path("datasets/cache/embeddings.sqlite")


class CachedEmbeddings(Embeddings):
    def __init__(self, model: str, host: str = DEFAULT_LOCAL_HOST, cache: Path = CACHE):
        self.model = model
        self.emb = OllamaEmbeddings(model=model, base_url=host)
        cache.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(cache, check_same_thread=False)
        self.conn.execute("CREATE TABLE IF NOT EXISTS emb (k TEXT PRIMARY KEY, model TEXT, dim INT, v BLOB)")
        self.lock = threading.Lock()
        self.last_duration_s = 0.0
        self.dim: int | None = None

    def _key(self, t: str) -> str:
        return hashlib.sha256(f"{self.model}|{t}".encode()).hexdigest()

    def embed(self, texts: list[str]) -> np.ndarray:
        t0 = time.perf_counter()
        keys = [self._key(t) for t in texts]
        out: dict[str, np.ndarray] = {}
        with self.lock:
            for k in keys:
                r = self.conn.execute("SELECT v FROM emb WHERE k=?", (k,)).fetchone()
                if r:
                    out[k] = np.frombuffer(r[0], dtype=np.float32)
        missing = [(k, t) for k, t in zip(keys, texts) if k not in out]
        if missing:
            vecs = self.emb.embed_documents([t for _, t in missing])
            with self.lock:
                for (k, _), v in zip(missing, vecs):
                    a = np.asarray(v, dtype=np.float32)
                    out[k] = a
                    self.conn.execute("INSERT OR REPLACE INTO emb VALUES (?,?,?,?)", (k, self.model, len(a), a.tobytes()))
                self.conn.commit()
        self.last_duration_s = time.perf_counter() - t0
        M = np.stack([out[k] for k in keys])
        self.dim = M.shape[1]
        return M

    # LangChain Embeddings protocol (so backends can use it directly)
    def embed_documents(self, texts):
        return self.embed(list(texts)).tolist()

    def embed_query(self, text):
        return self.embed([text])[0].tolist()
