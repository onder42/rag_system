# src/domain/rag/retrieval_service.py
from typing import Any, Dict, List


class RetrievalService:
    def __init__(self, vector_store):
        self.vector_store = vector_store

    def search(self, query: str, k: int = 3, score_threshold: float = 0.0) -> List[Dict[str, Any]]:
        return self.vector_store.similarity_search(query=query, k=k, score_threshold=score_threshold)
