import json
import sqlite3
import numpy as np
from app.config import DATABASE_PATH
from app.llm import AgentError

def connect():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection

def initialize_database():
    try:
        with connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    text TEXT NOT NULL,
                    embedding TEXT NOT NULL
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source)")
    except sqlite3.Error as exc:
        raise AgentError(f"Could not initialize the local vector store: {exc}")

def replace_source_chunks(source, content_hash, records):
    """Replace one source atomically; deterministic IDs prevent duplicate chunks."""
    try:
        with connect() as db:
            db.execute("DELETE FROM chunks WHERE source = ?", (source,))
            db.executemany(
                """INSERT INTO chunks (chunk_id, source, content_hash, text, embedding)
                   VALUES (?, ?, ?, ?, ?)""",
                [
                    (r["chunk_id"], source, content_hash, r["text"],
                     json.dumps(r["embedding"]))
                    for r in records
                ],
            )
    except sqlite3.Error as exc:
        raise AgentError(f"Could not save document chunks: {exc}")

def remove_sources_not_in(known_sources):
    try:
        with connect() as db:
            rows = db.execute("SELECT DISTINCT source FROM chunks").fetchall()
            for row in rows:
                if row["source"] not in known_sources:
                    db.execute("DELETE FROM chunks WHERE source = ?", (row["source"],))
    except sqlite3.Error as exc:
        raise AgentError(f"Could not synchronize the vector store: {exc}")

def search_similar(query_embedding, limit=5):
    try:
        with connect() as db:
            rows = db.execute(
                "SELECT chunk_id, source, text, embedding FROM chunks"
            ).fetchall()
        if not rows:
            return []
        query_vector = np.asarray(query_embedding, dtype=np.float32)
        results = []
        for row in rows:
            vector = np.asarray(json.loads(row["embedding"]), dtype=np.float32)
            denominator = float(np.linalg.norm(query_vector) * np.linalg.norm(vector))
            score = float(np.dot(query_vector, vector) / denominator) if denominator else 0.0
            results.append({
                "chunk_id": row["chunk_id"],
                "source": row["source"],
                "text": row["text"],
                "score": score,
            })
        return sorted(results, key=lambda item: item["score"], reverse=True)[:limit]
    except (sqlite3.Error, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise AgentError(f"Could not search the local vector store: {exc}")

def count_chunks():
    with connect() as db:
        return db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
