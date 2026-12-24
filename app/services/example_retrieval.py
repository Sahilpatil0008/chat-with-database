"""Semantic retrieval of validated question/SQL examples."""
from __future__ import annotations

from app.config import Settings
from app.retrieval.vector_store import EXAMPLES, VectorStore
from app.schemas.response_schemas import RetrievedExample


class ExampleRetrieval:
    def __init__(self, store: VectorStore, settings: Settings):
        self.store, self.settings = store, settings

    def retrieve(self, question: str, vector: list[float] | None = None) -> list[RetrievedExample]:
        if not self.settings.top_k_examples:
            return []
        hits = self.store.search(EXAMPLES, question, self.settings.top_k_examples, vector)
        return [RetrievedExample(question=h.metadata["question"], sql=h.metadata["sql"], score=h.score,
                                 explanation=h.metadata["explanation"], tables=h.metadata["tables"])
                for h in hits if h.score >= self.settings.min_similarity]
