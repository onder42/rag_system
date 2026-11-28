import json
import sqlite3
import struct
from typing import Any, Dict, List
import numpy as np
from src.domain.rag.chunk import Chunk


class SQLiteVectorStore:
    def __init__(self, db_path: str, embeddings: Any):
        self.db_path = db_path
        self.embeddings = embeddings
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL,
                    embedding BLOB NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_source ON chunks(source);")

    @staticmethod
    def _vector_to_blob(vector: List[float]) -> bytes:
        return struct.pack(f"{len(vector)}f", *vector)

    @staticmethod
    def _blob_to_vector(blob: bytes) -> np.ndarray:
        dims = len(blob) // 4
        return np.array(struct.unpack(f"{dims}f", blob), dtype=np.float32)

    def add_chunks(self, chunks: List[Chunk]):
        if not chunks:
            return

        total = len(chunks)
        with sqlite3.connect(self.db_path) as conn:
            for i, chunk in enumerate(chunks, 1):
                vector = self.embeddings.embed_query(chunk.content)
                blob = self._vector_to_blob(vector)
                conn.execute(
                    """
                    INSERT INTO chunks (source, content, metadata, embedding)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        chunk.metadata.get("source", ""),
                        chunk.content,
                        json.dumps(chunk.metadata),
                        blob,
                    ),
                )
                print(f"Embedded & saved chunk {i}/{total}")

    def _load_chunks(self):
        with sqlite3.connect(self.db_path) as conn:
            return conn.execute(
                "SELECT id, content, metadata, embedding FROM chunks"
            ).fetchall()



    def similarity_search(
        self, query: str, k: int = 3, score_threshold: float = 0.0
    ) -> List[Dict[str, Any]]:
        rows = self._load_chunks()
        if not rows:
            return []

        query_vector = np.array(self.embeddings.embed_query(query), dtype=np.float32)
        vectors = np.array([self._blob_to_vector(r[3]) for r in rows], dtype=np.float32)

        # Vectorized cosine similarity computation
        sims = np.dot(vectors, query_vector)
        sims /= (np.linalg.norm(vectors, axis=1) * np.linalg.norm(query_vector) + 1e-9)

        sorted_indices = np.argsort(sims)[::-1]

        results = []
        for idx in sorted_indices:
            score = float(sims[idx])
            if score < score_threshold:
                continue
            if len(results) >= k:
                break

            results.append({
                "id": rows[idx][0],
                "content": rows[idx][1],
                "metadata": json.loads(rows[idx][2]),
                "score": score,
            })

        return results
