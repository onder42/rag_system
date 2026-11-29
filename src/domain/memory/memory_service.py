from typing import Any, List
import numpy as np
from src.domain.memory.models import MemoryRecord
from src.utils.vector_math import cosine_similarities
from logs.logger import app_logger, error_logger


class MemoryService:
    def __init__(self, memory_store, embeddings: Any):
        self.memory_store = memory_store
        self.embeddings = embeddings

    def record(self, session_id: str, role: str, content: str) -> None:
        try:
            vector = self.embeddings.embed_query(content)
            self.memory_store.add(
                session_id=session_id,
                role=role,
                content=content,
                vector=vector,
            )
            app_logger.info(f"Recorded '{role}' memory for session '{session_id}'.")
        except Exception as e:
            error_logger.error(f"Failed to record memory for '{session_id}': {e}", exc_info=True)

    def retrieve_context(
        self, session_id: str, query: str, k: int = 5, score_threshold: float = 0.30
    ) -> str:
        try:
            records = self.memory_store.get_session_memories(session_id)
            if not records:
                return ""

            query_vector = np.array(self.embeddings.embed_query(query), dtype=np.float32)
            vectors = np.array([r["embedding"] for r in records], dtype=np.float32)
            sims = cosine_similarities(vectors, query_vector)

            sorted_indices = np.argsort(sims)[::-1]
            memories: List[MemoryRecord] = []

            for idx in sorted_indices:
                score = float(sims[idx])
                if score < score_threshold:
                    continue
                if len(memories) >= k:
                    break
                memories.append(
                    MemoryRecord(
                        role=records[idx]["role"],
                        content=records[idx]["content"],
                        score=score,
                    )
                )

            app_logger.info(
                f"Retrieved {len(memories)} memories for session '{session_id}'."
            )
            return "\n".join([f"[{m.role}] {m.content}" for m in memories])

        except Exception as e:
            error_logger.error(f"Memory retrieval failed for '{session_id}': {e}", exc_info=True)
            return ""