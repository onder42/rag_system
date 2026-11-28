# src/domain/memory/memory_service.py
from typing import List
from src.domain.memory.models import MemoryRecord


class MemoryService:
    def __init__(self, memory_store):
        self.memory_store = memory_store

    def record(self, session_id: str, role: str, content: str) -> None:
        self.memory_store.add(session_id=session_id, role=role, content=content)

    def retrieve_context(
        self, session_id: str, query: str, k: int = 5, score_threshold: float = 0.35
    ) -> str:
        memories: List[MemoryRecord] = self.memory_store.similarity_search(
            session_id=session_id, query=query, k=k, score_threshold=score_threshold
        )
        return "\n".join([f"[{m.role}] {m.content}" for m in memories])
