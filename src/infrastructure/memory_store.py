import sqlite3
from typing import Any, List
import numpy as np

from src.domain.memory.models import MemoryRecord
from src.utils.vector_math import vector_to_blob, blob_to_vector, cosine_similarities


class MemoryVectorStore:
    """SQLite persistence adapter for session-scoped conversation memories."""

    def __init__(self, db_path: str, embeddings: Any):
        self.db_path = db_path
        self.embeddings = embeddings
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding BLOB NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_session ON memories(session_id);")

    def add(self, session_id: str, role: str, content: str) -> None:
        vector = self.embeddings.embed_query(content)
        blob = vector_to_blob(vector)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO memories (session_id, role, content, embedding)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, role, content, blob),
            )

    def _load_session_memories(self, session_id: str):
        with sqlite3.connect(self.db_path) as conn:
            return conn.execute(
                """
                SELECT role, content, embedding
                FROM memories
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchall()

    def similarity_search(
        self, session_id: str, query: str, k: int = 3, score_threshold: float = 0.35
    ) -> List[MemoryRecord]:
        rows = self._load_session_memories(session_id)
        if not rows:
            return []

        query_vector = np.array(self.embeddings.embed_query(query), dtype=np.float32)
        vectors = np.array([blob_to_vector(r[2]) for r in rows], dtype=np.float32)

        sims = cosine_similarities(vectors, query_vector)
        sorted_indices = np.argsort(sims)[::-1]

        results = []
        for idx in sorted_indices:
            score = float(sims[idx])
            if score < score_threshold:
                continue
            if len(results) >= k:
                break
            results.append(
                MemoryRecord(
                    role=rows[idx][0],
                    content=rows[idx][1],
                    score=score,
                )
            )
        return results
