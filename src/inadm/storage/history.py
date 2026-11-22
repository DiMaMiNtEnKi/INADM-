"""Store analysis metadata in a local SQLite database."""

import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from inadm.inference.results import ResultStats
from inadm.sources.csv_source import SourceReceipt


@dataclass(frozen=True)
class AnalysisMetadata:
    models: tuple[str, ...]
    strategy: str
    stats: ResultStats
    source: SourceReceipt | None

    @classmethod
    def from_json(cls, value: str):
        data = json.loads(value)
        source = SourceReceipt(**data["source"]) if data["source"] else None
        return cls(tuple(data["models"]), data["strategy"], ResultStats(**data["stats"]), source)


@dataclass(frozen=True)
class HistoryEntry:
    id: int
    timestamp: str
    filename: str
    model: str
    total: int
    anomalies: int
    result_path: str | None
    metadata: AnalysisMetadata | None = None

    @property
    def models(self) -> tuple[str, ...]:
        return self.metadata.models if self.metadata else (self.model,)

    @property
    def strategy(self) -> str:
        return self.metadata.strategy if self.metadata else "majority"

    @property
    def disagreement(self) -> int:
        return self.metadata.stats.disagreement if self.metadata else 0


class HistoryStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS analyses (
                    id INTEGER PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    model TEXT NOT NULL,
                    total INTEGER NOT NULL,
                    anomalies INTEGER NOT NULL,
                    result_path TEXT,
                    metadata TEXT
                )
            """)
            columns = {row[1] for row in connection.execute("PRAGMA table_info(analyses)")}
            if "metadata" not in columns:
                connection.execute("ALTER TABLE analyses ADD COLUMN metadata TEXT")

    def record(
        self, filename: str, model: str, total: int, anomalies: int, result_path: Path | None,
        *, metadata: AnalysisMetadata | None = None,
    ) -> HistoryEntry:
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        saved = str(result_path.resolve()) if result_path else None
        payload = json.dumps(asdict(metadata)) if metadata else None
        with closing(sqlite3.connect(self.path)) as connection, connection:
            cursor = connection.execute(
                "INSERT INTO analyses (timestamp, filename, model, total, anomalies, result_path, metadata) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (timestamp, filename, model, total, anomalies, saved, payload),
            )
            return HistoryEntry(cursor.lastrowid, timestamp, filename, model, total, anomalies, saved, metadata)

    def entries(self) -> list[HistoryEntry]:
        with closing(sqlite3.connect(self.path)) as connection:
            rows = connection.execute(
                "SELECT id, timestamp, filename, model, total, anomalies, result_path, metadata "
                "FROM analyses ORDER BY id DESC"
            )
            return [HistoryEntry(*row[:-1], AnalysisMetadata.from_json(row[-1]) if row[-1] else None)
                    for row in rows]
