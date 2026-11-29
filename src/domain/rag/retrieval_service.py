from typing import Any, Dict, List, Optional
import numpy as np
from src.utils.vector_math import cosine_similarities, maximal_marginal_relevance


class RetrievalService:
    def __init__(self, vector_store, embeddings: Any):
        self.vector_store = vector_store
        self.embeddings = embeddings

    def _fetch_candidates(self, source: Optional[str] = None) -> List[Dict[str, Any]]:
        if source:
            return self.vector_store.get_chunks_by_source(source)
        return self.vector_store.get_all_chunks()

    def search(
        self,
        query: str,
        k: int = 3,
        score_threshold: float = 0.0,
        source: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Standard cosine similarity search."""
        records = self._fetch_candidates(source)
        if not records:
            return []

        query_vector = np.array(self.embeddings.embed_query(query), dtype=np.float32)
        vectors = np.array([r["embedding"] for r in records], dtype=np.float32)
        sims = cosine_similarities(vectors, query_vector)

        sorted_indices = np.argsort(sims)[::-1]
        results = []
        for idx in sorted_indices:
            score = float(sims[idx])
            if score < score_threshold:
                continue
            if len(results) >= k:
                break
            results.append({
                "id": records[idx]["id"],
                "content": records[idx]["content"],
                "metadata": records[idx]["metadata"],
                "score": score,
            })
        return results

    def mmr_search(
        self,
        query: str,
        k: int = 3,
        lambda_mult: float = 0.5,
        source: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Maximal Marginal Relevance search balancing relevance and diversity."""
        records = self._fetch_candidates(source)
        if not records:
            return []

        query_vector = np.array(self.embeddings.embed_query(query), dtype=np.float32)
        vectors = np.array([r["embedding"] for r in records], dtype=np.float32)

        sims = cosine_similarities(vectors, query_vector)
        selected_indices = maximal_marginal_relevance(
            vectors=vectors,
            query_vector=query_vector,
            k=k,
            lambda_mult=lambda_mult,
        )

        return [
            {
                "id": records[idx]["id"],
                "content": records[idx]["content"],
                "metadata": records[idx]["metadata"],
                "score": float(sims[idx]),
            }
            for idx in selected_indices
        ]