from typing import Any, Dict, List
from src.utils.vector_math import vector_to_blob, blob_to_vector
from src.infrastructure.sqlite_connection import SQLiteConnectionManager


class MemoryVectorStore:
    """Pure SQLite persistence adapter for session-scoped conversation memories."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self.conn_manager = SQLiteConnectionManager(db_path)
        self._init_db()

    def _init_db(self) -> None:
        with self.conn_manager.connect() as conn:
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

    def add(self, session_id: str, role: str, content: str, vector: List[float]) -> None:
        """Inserts a pre-embedded memory record into SQLite."""
        blob = vector_to_blob(vector)
        with self.conn_manager.connect() as conn:
            conn.execute(
                """
                INSERT INTO memories (session_id, role, content, embedding)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, role, content, blob),
            )

    def get_session_memories(self, session_id: str) -> List[Dict[str, Any]]:
        """Fetches all stored memories and unpacked embedding arrays for a session."""
        with self.conn_manager.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, role, content, embedding
                FROM memories
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchall()

        return [
            {
                "id": r[0],
                "role": r[1],
                "content": r[2],
                "embedding": blob_to_vector(r[3]),
            }
            for r in rows
        ]
