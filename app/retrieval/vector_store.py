"""Thin wrapper over a persistent Chroma client using cosine similarity."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.retrieval.embeddings import Embedder
from app.schemas.response_schemas import RetrievedDoc

SCHEMA, EXAMPLES = "schema", "sql_examples"


class VectorStore:
    def __init__(self, path: str, embedder: Embedder):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=path, settings=ChromaSettings(anonymized_telemetry=False))
        self.embedder = embedder

    def _name(self, collection: str) -> str:
        # Vectors from different models are not comparable, so each model gets its own collection.
        return f"{collection}-{hashlib.md5(self.embedder.name.encode()).hexdigest()[:8]}"

    def sync(self, collection: str, docs: list[RetrievedDoc]) -> bool:
        """Replace the collection when its content changed. Returns True if it was re-indexed."""
        name = self._name(collection)
        digest = hashlib.sha256(json.dumps([d.model_dump(exclude={"score"}) for d in docs], sort_keys=True,
                                           default=str).encode()).hexdigest()
        existing = {c.name: c for c in self.client.list_collections()}
        if name in existing:
            if (existing[name].metadata or {}).get("digest") == digest and existing[name].count() == len(docs):
                return False
            self.client.delete_collection(name)
        vectors = self.embedder.embed([d.text for d in docs])
        # The digest is written last, so an interrupted index is rebuilt next time.
        col = self.client.create_collection(name, metadata={"digest": "building"}, embedding_function=None,
                                            configuration={"hnsw": {"space": "cosine"}})
        col.add(ids=[d.id for d in docs], documents=[d.text for d in docs], embeddings=vectors,
                metadatas=[{"kind": d.kind, "data": json.dumps(d.metadata, default=str)} for d in docs])
        col.modify(metadata={"digest": digest})
        return True

    def search(self, collection: str, query: str, k: int, vector: list[float] | None = None) -> list[RetrievedDoc]:
        col = self.client.get_collection(self._name(collection), embedding_function=None)
        found = col.query(query_embeddings=[vector or self.embedder.embed([query])[0]], n_results=min(k, col.count()),
                          include=["documents", "metadatas", "distances"])
        return [RetrievedDoc(id=i, kind=m["kind"], text=d, score=round(1 - dist, 4), metadata=json.loads(m["data"]))
                for i, d, m, dist in zip(found["ids"][0], found["documents"][0], found["metadatas"][0], found["distances"][0])]
