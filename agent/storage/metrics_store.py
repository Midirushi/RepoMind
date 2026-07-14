import sqlite3
import json
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
from pathlib import Path


class MetricsStore:
    """SQLite-based metrics and execution history storage.
    Interface compatible with future PostgreSQL migration."""
    
    def __init__(self, db_path: str = ".repomind/metrics.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
    
    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    user_input TEXT NOT NULL,
                    intent TEXT,
                    status TEXT DEFAULT 'running',
                    start_time TEXT,
                    end_time TEXT,
                    total_steps INTEGER DEFAULT 0,
                    token_used INTEGER DEFAULT 0,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS executions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    tool_name TEXT,
                    tool_args TEXT,
                    result TEXT,
                    duration_ms REAL,
                    timestamp TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS evaluations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    correctness REAL,
                    completeness REAL,
                    safety REAL,
                    overall REAL,
                    reasoning TEXT,
                    timestamp TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                )
            """)
            conn.commit()
    
    def create_session(self, session_id: str, user_input: str, intent: str) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO sessions (session_id, user_input, intent, start_time) VALUES (?, ?, ?, ?)",
                (session_id, user_input, intent, datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
        return True
    
    def finish_session(self, session_id: str, status: str, steps: int, tokens: int):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE sessions SET status = ?, end_time = ?, total_steps = ?, token_used = ? WHERE session_id = ?",
                (status, datetime.now(timezone.utc).isoformat(), steps, tokens, session_id),
            )
            conn.commit()
    
    def log_execution(self, session_id: str, step: int, tool_name: str, tool_args: Dict, result: str, duration_ms: float):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO executions (session_id, step, tool_name, tool_args, result, duration_ms) VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, step, tool_name, json.dumps(tool_args), result, duration_ms),
            )
            conn.commit()
    
    def log_evaluation(self, session_id: str, scores: Dict[str, Any]):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO evaluations (session_id, correctness, completeness, safety, overall, reasoning) VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, scores.get("correctness"), scores.get("completeness"), scores.get("safety"), scores.get("overall"), scores.get("reasoning")),
            )
            conn.commit()
    
    def get_session_history(self, session_id: str) -> Optional[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            return dict(row) if row else None
    
    def list_sessions(self, limit: int = 100) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]