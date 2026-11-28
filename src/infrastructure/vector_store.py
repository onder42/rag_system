import json
import sqlite3
from typing import Any, Dict, List
import numpy as np

from src.domain.rag.chunk import Chunk
from src.utils.vector_math import vector_to_blob, blob_to_vector, cosine_similarities


class SQLiteVectorStore:
    """SQLite persistence adapter for document chunks and embeddings."""

    def __init__(self, db_path: str, embeddings: Any):
        self.db_path = db_path
        self.embeddings = embeddings
        self._init_db()

    def _init_db(self) -> None:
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

    def add_chunks(self, chunks: List[Chunk]) -> None:
        if not chunks:
            return

        total = len(chunks)
        with sqlite3.connect(self.db_path) as conn:
            for i, chunk in enumerate(chunks, 1):
                vector = self.embeddings.embed_query(chunk.content)
                blob = vector_to_blob(vector)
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
        vectors = np.array([blob_to_vector(r[3]) for r in rows], dtype=np.float32)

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
                "id": rows[idx][0],
                "content": rows[idx][1],
                "metadata": json.loads(rows[idx][2]),
                "score": score,
            })
        return results
