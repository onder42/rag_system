import os
import json
import sqlite3
from typing import Any, Dict, List
from src.domain.rag.chunk import Chunk
from src.utils.vector_math import vector_to_blob, blob_to_vector


class SQLiteVectorStore:
    """Pure SQLite persistence adapter for document chunks and embeddings."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        db_dir = os.path.dirname(self.db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)

        conn = sqlite3.connect(self.db_path)
        try:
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
            conn.commit()
        finally:
            conn.close()

    def add_chunks(self, chunks: List[Chunk], vectors: List[List[float]]) -> None:
        """Inserts pre-embedded chunks into the database."""
        if not chunks:
            return
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length.")

        conn = sqlite3.connect(self.db_path)
        try:
            for chunk, vector in zip(chunks, vectors):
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
            conn.commit()
        finally:
            conn.close()

    def source_exists(self, source: str) -> bool:
        """Checks if any chunks for the given source path already exist in SQLite."""
        conn = sqlite3.connect(self.db_path)
        try:
            row = conn.execute(
                "SELECT 1 FROM chunks WHERE source = ? LIMIT 1",
                (source,),
            ).fetchone()
            return row is not None
        finally:
            conn.close()

    def get_all_chunks(self, source: str | None = None) -> List[Dict[str, Any]]:
        """Fetches all stored chunks or chunks filtered by source and unpacked embedding arrays."""
        conn = sqlite3.connect(self.db_path)
        try:
            if source is not None:
                rows = conn.execute(
                    "SELECT id, source, content, metadata, embedding FROM chunks WHERE source = ?",
                    (source,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, source, content, metadata, embedding FROM chunks"
                ).fetchall()
        finally:
            conn.close()

        return [
            {
                "id": r[0],
                "source": r[1],
                "content": r[2],
                "metadata": json.loads(r[3]),
                "embedding": blob_to_vector(r[4]),
            }
            for r in rows
        ]

    def get_chunks_by_source(self, source: str) -> List[Dict[str, Any]]:
        """Fetches all stored chunks for a specific document source."""
        conn = sqlite3.connect(self.db_path)
        try:
            rows = conn.execute(
                "SELECT id, source, content, metadata, embedding FROM chunks WHERE source = ?",
                (source,),
            ).fetchall()
        finally:
            conn.close()

        return [
            {
                "id": r[0],
                "source": r[1],
                "content": r[2],
                "metadata": json.loads(r[3]),
                "embedding": blob_to_vector(r[4]),
            }
            for r in rows
        ]