import os
import sqlite3
from typing import Any, Dict, List
from src.utils.vector_math import vector_to_blob, blob_to_vector


class MemoryVectorStore:
    """Pure SQLite persistence adapter for session-scoped conversation memories."""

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
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding BLOB NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_session ON memories(session_id);")
            conn.commit()
        finally:
            conn.close()

    def add(self, session_id: str, role: str, content: str, vector: List[float]) -> None:
        """Inserts a pre-embedded memory record into SQLite."""
        blob = vector_to_blob(vector)
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                """
                INSERT INTO memories (session_id, role, content, embedding)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, role, content, blob),
            )
            conn.commit()
        finally:
            conn.close()

    def get_session_memories(self, session_id: str) -> List[Dict[str, Any]]:
        """Fetches all stored memories and unpacked embedding arrays for a session."""
        conn = sqlite3.connect(self.db_path)
        try:
            rows = conn.execute(
                """
                SELECT id, role, content, embedding
                FROM memories
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchall()
        finally:
            conn.close()

        return [
            {
                "id": r[0],
                "role": r[1],
                "content": r[2],
                "embedding": blob_to_vector(r[3]),
            }
            for r in rows
        ]