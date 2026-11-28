import sqlite3
import struct
import numpy as np
from src.domain.memory_v2.models import MemoryRecord

class MemoryVectorStore:
    def __init__(self, db_path, embeddings):
        self.db_path = db_path
        self.embeddings = embeddings
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            # Added session_id to protect multi-agent state separation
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

    @staticmethod
    def _vector_to_blob(vector):
        return struct.pack(f"{len(vector)}f", *vector)

    @staticmethod
    def _blob_to_vector(blob):
        dims = len(blob) // 4
        return np.array(struct.unpack(f"{dims}f", blob), dtype=np.float32)

    def add(self, session_id: str, role: str, content: str):
        vector = self.embeddings.embed_query(content)
        blob = self._vector_to_blob(vector)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO memories (session_id, role, content, embedding)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, role, content, blob)
            )

    def _load_session_memories(self, session_id: str):
        with sqlite3.connect(self.db_path) as conn:
            return conn.execute(
                """
                SELECT role, content, embedding 
                FROM memories 
                WHERE session_id = ?
                """, 
                (session_id,)
            ).fetchall()

    def similarity_search(self, session_id: str, query: str, k: int = 3, score_threshold: float = 0.35):
        rows = self._load_session_memories(session_id)
        if not rows:
            return []

        query_vector = np.array(self.embeddings.embed_query(query), dtype=np.float32)
        vectors = np.array([self._blob_to_vector(r[2]) for r in rows], dtype=np.float32)

        # Vectorized cosine similarity computation
        sims = np.dot(vectors, query_vector)
        sims /= (np.linalg.norm(vectors, axis=1) * np.linalg.norm(query_vector) + 1e-9)

        # Get sorted descending indices
        sorted_indices = np.argsort(sims)[::-1]
        
        results = []
        for idx in sorted_indices:
            score = float(sims[idx])
            # DYNAMIC FILTERING: Drops token usage if the memory signal is weak
            if score < score_threshold:
                continue
            
            if len(results) >= k:
                break

            results.append(
                MemoryRecord(
                    role=rows[idx][0],
                    content=rows[idx][1],
                    score=score
                )
            )
        return results
