import os
import sqlite3
import pytest
from src.infrastructure.sqlite_connection import SQLiteConnectionManager


def test_sqlite_connection_directory_creation(tmp_path):
    """Test that SQLiteConnectionManager automatically creates parent directories for the database path."""
    nested_dir = tmp_path / "nested" / "sub" / "dir"
    db_path = str(nested_dir / "test.db")
    
    assert not nested_dir.exists()
    
    manager = SQLiteConnectionManager(db_path=db_path)
    with manager.connect() as conn:
        assert conn is not None
        cursor = conn.cursor()
        cursor.execute("CREATE TABLE test (id INTEGER PRIMARY KEY)")
        cursor.execute("INSERT INTO test (id) VALUES (1)")
        conn.commit()
        
    assert nested_dir.exists()
    assert os.path.exists(db_path)


def test_sqlite_connection_successful_commit(tmp_path):
    """Test that transactions are successfully committed when no exceptions are raised."""
    db_path = str(tmp_path / "commit_test.db")
    manager = SQLiteConnectionManager(db_path=db_path)
    
    with manager.connect() as conn:
        cursor = conn.cursor()
        cursor.execute("CREATE TABLE items (name TEXT)")
        cursor.execute("INSERT INTO items (name) VALUES ('apple')")
        
    # Open a new connection to verify data was committed
    with manager.connect() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM items")
        row = cursor.fetchone()
        assert row is not None
        assert row[0] == 'apple'


def test_sqlite_connection_automatic_rollback(tmp_path):
    """Test that transactions are automatically rolled back if an exception occurs inside the context manager."""
    db_path = str(tmp_path / "rollback_test.db")
    manager = SQLiteConnectionManager(db_path=db_path)
    
    # Initialize table first in a successful transaction
    with manager.connect() as conn:
        cursor = conn.cursor()
        cursor.execute("CREATE TABLE items (name TEXT)")
        cursor.execute("INSERT INTO items (name) VALUES ('apple')")
        
    # Attempt an insertion that fails and raises an exception
    with pytest.raises(ValueError, match="Intentional failure"):
        with manager.connect() as conn:
            cursor = conn.cursor()
            cursor.execute("INSERT INTO items (name) VALUES ('banana')")
            raise ValueError("Intentional failure")
            
    # Verify that 'banana' was rolled back, but 'apple' remains
    with manager.connect() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM items")
        rows = cursor.fetchall()
        names = [r[0] for r in rows]
        assert 'apple' in names
        assert 'banana' not in names


def test_sqlite_connection_deterministic_close(tmp_path):
    """Test that the connection is deterministically closed after exiting the connect() context manager."""
    db_path = str(tmp_path / "close_test.db")
    manager = SQLiteConnectionManager(db_path=db_path)
    
    conn_ref = None
    with manager.connect() as conn:
        conn_ref = conn
        cursor = conn.cursor()
        cursor.execute("SELECT 1")
        
    # Attempting to execute a query on the closed connection should raise sqlite3.ProgrammingError
    with pytest.raises(sqlite3.ProgrammingError):
        conn_ref.execute("SELECT 1")
