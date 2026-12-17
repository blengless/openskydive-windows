"""SQLite-backed session + audit log.

Only structured session metadata and events are persisted locally. Screen frames
and audio are never written to disk (privacy by design, mirroring Skydive's
"no screen/audio retention" stance).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class Store:
    def __init__(self, path: Path | str) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if self.path != ":memory:":
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA synchronous=NORMAL")
            except sqlite3.DatabaseError:
                pass
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    task TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'running',
                    mode TEXT NOT NULL DEFAULT 'virtual',
                    provider TEXT NOT NULL DEFAULT '',
                    model TEXT NOT NULL DEFAULT '',
                    started_at REAL NOT NULL,
                    ended_at REAL,
                    step_count INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    ts REAL NOT NULL,
                    type TEXT NOT NULL,
                    data TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id, id);
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
            # Lightweight migration for databases created before usage columns existed.
            cols = {row[1] for row in self._conn.execute("PRAGMA table_info(sessions)").fetchall()}
            if "input_tokens" not in cols:
                self._conn.execute("ALTER TABLE sessions ADD COLUMN input_tokens INTEGER NOT NULL DEFAULT 0")
            if "output_tokens" not in cols:
                self._conn.execute("ALTER TABLE sessions ADD COLUMN output_tokens INTEGER NOT NULL DEFAULT 0")

    # ---------------------------------------------------------------- sessions
    def create_session(
        self,
        session_id: str,
        task: str,
        *,
        mode: str,
        provider: str,
        model: str,
        started_at: float | None = None,
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO sessions (id, task, status, mode, provider, model, started_at) VALUES (?, ?, 'running', ?, ?, ?, ?)",
                (session_id, task, mode, provider, model, started_at or time.time()),
            )

    def update_session(self, session_id: str, **fields: Any) -> None:
        allowed = {"status", "ended_at", "step_count", "input_tokens", "output_tokens"}
        pairs = [(k, v) for k, v in fields.items() if k in allowed]
        if not pairs:
            return
        sql = "UPDATE sessions SET " + ", ".join(f"{k} = ?" for k, _ in pairs) + " WHERE id = ?"
        with self._lock, self._conn:
            self._conn.execute(sql, [v for _, v in pairs] + [session_id])

    def list_sessions(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sessions ORDER BY started_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------------ events
    def add_event(
        self,
        session_id: str,
        type_: str,
        data: dict[str, Any],
        ts: float | None = None,
        *,
        progress: tuple[int, int, int] | None = None,
    ) -> dict[str, Any]:
        """Commit the event and optional (steps, input tokens, output tokens) together."""
        ts = ts or time.time()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO events (session_id, ts, type, data) VALUES (?, ?, ?, ?)",
                (session_id, ts, type_, json.dumps(data, ensure_ascii=False)),
            )
            event_id = cur.lastrowid
            if progress is not None:
                self._conn.execute(
                    "UPDATE sessions SET step_count=?, input_tokens=?, output_tokens=? WHERE id=?",
                    (*progress, session_id),
                )
        return {"id": event_id, "session_id": session_id, "ts": ts, "type": type_, "data": data}

    def get_events(self, session_id: str, limit: int = 500) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, session_id, ts, type, data FROM events WHERE session_id = ? ORDER BY id ASC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            try:
                item["data"] = json.loads(item["data"])
            except ValueError:
                item["data"] = {}
            out.append(item)
        return out

    # ---------------------------------------------------------------- memories
    def add_memory(self, text: str) -> dict[str, Any]:
        text = text.strip()
        ts = time.time()
        with self._lock, self._conn:
            cur = self._conn.execute("INSERT INTO memories (text, created_at) VALUES (?, ?)", (text, ts))
            mem_id = cur.lastrowid
        return {"id": mem_id, "text": text, "created_at": ts}

    def list_memories(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, text, created_at FROM memories ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def list_memories_text(self, limit: int = 30) -> list[str]:
        return [m["text"] for m in reversed(self.list_memories(limit))]

    def delete_memory(self, memory_id: int) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            return cur.rowcount > 0

    def clear_memories(self) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM memories")
            return cur.rowcount

    def total_usage(self) -> dict[str, int]:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(input_tokens), 0) AS i, COALESCE(SUM(output_tokens), 0) AS o FROM sessions"
            ).fetchone()
        return {"input_tokens": int(row["i"]), "output_tokens": int(row["o"])}

    def mark_stale_running(self) -> int:
        """Close sessions left 'running' by a previous crash/terminated process."""
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE sessions SET status = 'interrupted', ended_at = COALESCE(ended_at, ?) WHERE status = 'running'",
                (time.time(),),
            )
            return cur.rowcount

    def close(self) -> None:
        with self._lock:
            self._conn.close()
