"""Store analysis metadata in a local SQLite database."""

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class HistoryEntry:
    id: int
    timestamp: str
    filename: str
    model: str
    total: int
    anomalies: int
    result_path: str | None


class HistoryStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS analyses (
                    id INTEGER PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    model TEXT NOT NULL,
                    total INTEGER NOT NULL,
                    anomalies INTEGER NOT NULL,
                    result_path TEXT
                )
            """)

    def record(
        self, filename: str, model: str, total: int, anomalies: int, result_path: Path | None
    ) -> HistoryEntry:
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        saved = str(result_path.resolve()) if result_path else None
        with closing(sqlite3.connect(self.path)) as connection, connection:
            cursor = connection.execute(
                "INSERT INTO analyses (timestamp, filename, model, total, anomalies, result_path) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (timestamp, filename, model, total, anomalies, saved),
            )
            return HistoryEntry(cursor.lastrowid, timestamp, filename, model, total, anomalies, saved)

    def entries(self) -> list[HistoryEntry]:
        with closing(sqlite3.connect(self.path)) as connection:
            rows = connection.execute(
                "SELECT id, timestamp, filename, model, total, anomalies, result_path "
                "FROM analyses ORDER BY id DESC"
            )
            return [HistoryEntry(*row) for row in rows]
