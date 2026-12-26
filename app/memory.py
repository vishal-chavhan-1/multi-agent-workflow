"""Persistent memory: task history + conversation events.

SQLite by default (zero setup, file survives restarts). The store
interface is deliberately small so it can be swapped for PostgreSQL
(see docker-compose.yml) without touching the graph or API.
"""
import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone


class MemoryStore:
    def __init__(self, path=None):
        self.path = path or os.getenv("MEMORY_DB", "memory.db")
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False,
                                     timeout=30)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=30000")
        with self._lock, self._conn:
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS tasks (
                       id TEXT PRIMARY KEY, session_id TEXT, goal TEXT,
                       status TEXT, state_json TEXT, created_at TEXT,
                       updated_at TEXT)""")
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS events (
                       id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT,
                       task_id TEXT, role TEXT, content TEXT, created_at TEXT)""")

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat()

    def save_task(self, state: dict, task_id=None) -> str:
        task_id = task_id or uuid.uuid4().hex
        now = self._now()
        with self._lock, self._conn:
            existing = self._conn.execute(
                "SELECT state_json FROM tasks WHERE id = ?",
                (task_id,)).fetchone()
            old_draft = (json.loads(existing["state_json"]).get("draft")
                         if existing else None)
            self._conn.execute(
                """INSERT INTO tasks (id, session_id, goal, status, state_json,
                                      created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET status=excluded.status,
                       state_json=excluded.state_json, updated_at=excluded.updated_at""",
                (task_id, state["session_id"], state["goal"], state["status"],
                 json.dumps(state), now, now))
            if not existing:  # updates must not duplicate history events
                self._conn.execute(
                    "INSERT INTO events (session_id, task_id, role, content, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (state["session_id"], task_id, "user", state["goal"], now))
            if state.get("draft") and state["draft"] != old_draft:
                self._conn.execute(
                    "INSERT INTO events (session_id, task_id, role, content, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (state["session_id"], task_id, "assistant", state["draft"], now))
        return task_id

    def get_task(self, task_id):
        with self._lock:
            row = self._conn.execute("SELECT * FROM tasks WHERE id = ?",
                                     (task_id,)).fetchone()
        if not row:
            return None
        state = json.loads(row["state_json"])
        state["id"] = row["id"]
        state["created_at"] = row["created_at"]
        return state

    def list_tasks(self, session_id=None, limit=20):
        query = "SELECT id, session_id, goal, status, created_at FROM tasks"
        params = []
        if session_id:
            query += " WHERE session_id = ?"
            params.append(session_id)
        query += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        params.append(max(1, min(int(limit), 100)))
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def session_history(self, session_id, limit=50):
        with self._lock:
            rows = self._conn.execute(
                "SELECT task_id, role, content, created_at FROM events "
                "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, max(1, min(int(limit), 200)))).fetchall()
        return [dict(r) for r in reversed(rows)]

    def close(self):
        with self._lock:
            self._conn.close()
