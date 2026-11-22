"""Disk-backed indexing of prediction metadata for paginated, sorted results."""

import sqlite3
from collections.abc import Callable
from contextlib import closing
from math import ceil
from pathlib import Path

from inadm.inference.analysis import AnalysisCancelled
from inadm.inference.results import ResultStats, read_results, result_columns


class ResultIndex:
    """A disposable SQLite index with no original traffic features."""

    def __init__(self, path: Path, columns: tuple[str, ...], stats: ResultStats):
        self.path = path
        self.columns = columns
        self.stats = stats

    @classmethod
    def build(
        cls, path: Path, predictions: Path, legacy_model: str | None = None,
        *, cancelled: Callable[[], bool] = lambda: False,
        progress: Callable[[int], None] = lambda _: None,
    ):
        path.touch(exist_ok=False)
        try:
            with read_results(predictions, legacy_model) as (_, models, rows):
                columns = result_columns(models)
                stats = ResultStats.empty(models)
                # Column names are derived exclusively from supported model keys.
                fields = ["row INTEGER PRIMARY KEY", *(
                    f"{name} {'REAL' if name.endswith('_score') else 'INTEGER'}"
                    for name in columns[1:]
                )]
                with closing(sqlite3.connect(path)) as db, db:
                    db.execute(f"CREATE TABLE predictions ({', '.join(fields)})")

                    def checked_rows():
                        for row in rows:
                            if stats.total % 2048 == 0:
                                if cancelled():
                                    raise AnalysisCancelled
                                progress(stats.total)
                            stats.add(row)
                            yield row

                    placeholders = ",".join("?" for _ in columns)
                    db.executemany(f"INSERT INTO predictions VALUES ({placeholders})", checked_rows())
                    if cancelled():
                        raise AnalysisCancelled
                    db.execute("CREATE INDEX votes ON predictions(votes_for_anomaly)")
                    db.execute("CREATE INDEX classification ON predictions(ensemble_prediction)")
                    for name in columns:
                        if name.endswith("_score"):
                            db.execute(f"CREATE INDEX idx_{name} ON predictions({name})")
                    if cancelled():
                        raise AnalysisCancelled
                return cls(path, columns, stats)
        except Exception:
            path.unlink(missing_ok=True)
            raise

    def page(
        self, number: int, size: int, *, decision: int | None = None,
        votes: int | None = None, row: int | None = None, sort: int = 0,
        descending: bool = False,
    ) -> tuple[int, int, list[tuple]]:
        if not 0 <= sort < len(self.columns) or size <= 0:
            raise ValueError("Invalid result page or sort column.")
        filters = [
            (column, value) for column, value in
            (("ensemble_prediction", decision), ("votes_for_anomaly", votes), ("row", row))
            if value is not None
        ]
        where = " WHERE " + " AND ".join(f"{column} = ?" for column, _ in filters) if filters else ""
        values = tuple(value for _, value in filters)
        direction = "DESC" if descending else "ASC"
        order = f"{self.columns[sort]} {direction}"
        if sort:
            order += f", row {direction}"
        with closing(sqlite3.connect(self.path)) as db:
            count = db.execute(f"SELECT count(*) FROM predictions{where}", values).fetchone()[0]
            pages = max(1, ceil(count / size))
            number = max(0, min(pages - 1, number))
            data = db.execute(
                f"SELECT * FROM predictions{where} ORDER BY {order} LIMIT ? OFFSET ?",
                (*values, size, number * size),
            ).fetchall()
        return number, pages, data
