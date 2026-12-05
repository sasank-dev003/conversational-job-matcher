import json
import os
import sqlite3
import threading
from typing import List, Optional

from .schemas import UserPreferenceProfile


class MemoryStore:
    def __init__(self, db_path: str = "data/preferences.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS profiles (
                session_id TEXT PRIMARY KEY,
                data TEXT NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def load(self, session_id: str) -> UserPreferenceProfile:
        with self._lock:
            cur = self._conn.execute(
                "SELECT data FROM profiles WHERE session_id = ?", (session_id,)
            )
            row = cur.fetchone()
        if row is None:
            return UserPreferenceProfile()
        return UserPreferenceProfile.model_validate_json(row[0])

    def save(self, session_id: str, profile: UserPreferenceProfile) -> None:
        import time

        data = profile.model_dump_json()
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO profiles (session_id, data, updated_at) VALUES (?, ?, ?)",
                (session_id, data, time.time()),
            )
            self._conn.commit()

    def update(
        self,
        session_id: str,
        updates: UserPreferenceProfile,
        replace_fields: Optional[List[str]] = None,
    ) -> UserPreferenceProfile:
        current = self.load(session_id)
        merged = current.merge(updates, replace_fields)
        self.save(session_id, merged)
        return merged

    def close(self) -> None:
        with self._lock:
            self._conn.close()
