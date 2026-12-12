"""LangChain-compatible vector store backends behind one interface.

All run locally (in-process / in-memory or a local path). Each agent gets an isolated
collection/namespace.
"""
from __future__ import annotations

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from gurrthspracht.memory.reference import NumpyStore


class NormalizedEmbeddings(Embeddings):
    """Unit-normalise vectors so inner-product search equals cosine similarity (FAISS)."""

    def __init__(self, base):
        self.base = base

    def embed_documents(self, texts):
        M = np.asarray(self.base.embed_documents(texts), dtype=np.float32)
        return (M / np.linalg.norm(M, axis=1, keepdims=True)).tolist()

    def embed_query(self, text):
        v = np.asarray(self.base.embed_query(text), dtype=np.float32)
        return (v / np.linalg.norm(v)).tolist()


class LCStore:
    """Wraps a LangChain VectorStore exposing add/search returning (doc_id, score)."""

    def __init__(self, name: str, store):
        self.name = name
        self.store = store

    def add(self, docs: list[dict]):
        self.store.add_documents([Document(page_content=d["text"], metadata={"doc_id": d["doc_id"]}, id=d["doc_id"])
                                  for d in docs], ids=[d["doc_id"] for d in docs])

    def search(self, query: str, k: int):
        res = self.store.similarity_search_with_score(query, k=k)
        # Normalise score semantics: Chroma returns cosine DISTANCE (lower = closer); every
        # other backend returns similarity. (Recorded finding: raw score semantics differ.)
        if self.name == "chroma":
            return [(doc.metadata["doc_id"], 1.0 - float(s)) for doc, s in res]
        return [(doc.metadata["doc_id"], float(s)) for doc, s in res]

    def mmr(self, query: str, k: int, fetch_k: int = 20, lambda_mult: float = 0.5):
        res = self.store.max_marginal_relevance_search(query, k=k, fetch_k=fetch_k, lambda_mult=lambda_mult)
        return [(d.metadata["doc_id"], float("nan")) for d in res]


def make_store(kind: str, embeddings, namespace: str):
    if kind == "numpy":
        return NumpyStore(embeddings)
    if kind == "inmemory":
        return LCStore("inmemory", InMemoryVectorStore(embeddings))
    if kind == "chroma":
        import chromadb
        from langchain_chroma import Chroma
        client = chromadb.EphemeralClient()
        return LCStore("chroma", Chroma(collection_name=namespace.replace("/", "_")[:60], embedding_function=embeddings,
                                        client=client, collection_metadata={"hnsw:space": "cosine"}))
    if kind == "faiss":
        import faiss
        from langchain_community.docstore.in_memory import InMemoryDocstore
        from langchain_community.vectorstores import FAISS
        from langchain_community.vectorstores.utils import DistanceStrategy
        ne = NormalizedEmbeddings(embeddings)
        dim = len(ne.embed_query("probe"))
        return LCStore("faiss", FAISS(ne, faiss.IndexFlatIP(dim), InMemoryDocstore(), {},
                                      distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT))
    if kind == "qdrant":
        return QdrantLocal(embeddings, namespace)
    raise ValueError(kind)


class QdrantLocal:
    """Qdrant in local (in-process) mode via qdrant-client."""
    name = "qdrant"

    def __init__(self, embeddings, namespace: str):
        from qdrant_client import QdrantClient
        self.e = embeddings
        self.client = QdrantClient(":memory:")
        self.coll = namespace.replace("/", "_")
        self.ids: list[str] = []

    def add(self, docs: list[dict]):
        from qdrant_client.models import Distance, PointStruct, VectorParams
        vecs = self.e.embed([d["text"] for d in docs])
        if self.client.collection_exists(self.coll):
            self.client.delete_collection(self.coll)
        self.client.create_collection(self.coll, vectors_config=VectorParams(size=vecs.shape[1], distance=Distance.COSINE))
        self.ids = [d["doc_id"] for d in docs]
        self.client.upsert(self.coll, [PointStruct(id=i, vector=v.tolist(), payload={"doc_id": d["doc_id"]})
                                        for i, (d, v) in enumerate(zip(docs, vecs))])

    def search(self, query: str, k: int):
        q = self.e.embed([query])[0].tolist()
        res = self.client.query_points(self.coll, query=q, limit=k).points
        return [(p.payload["doc_id"], float(p.score)) for p in res]
