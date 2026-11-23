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
                    db.execute("CREATE INDEX disagreement ON predictions(disagreement)")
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

    def query_filters(self, *, decision=None, votes=None, row=None, disagreement=None,
                      category=None, outlier=None):
        tests = [
            (f"p.{column} = ?", value) for column, value in
            (("ensemble_prediction", decision), ("votes_for_anomaly", votes), ("row", row),
             ("disagreement", disagreement))
            if value is not None
        ]
        join = ""
        if category is not None:
            join = " JOIN source_annotations a USING(row)"
            tests.append(("a.category = ?", category))
        conditions = [test for test, _ in tests]
        if outlier is not None:
            models = self.stats.by_model
            if outlier not in models or len(models) != 3:
                raise ValueError("A lone dissenting model requires three selected models.")
            first, second = (key for key in models if key != outlier)
            conditions.append(f"p.{first}_prediction = p.{second}_prediction")
            conditions.append(f"p.{outlier}_prediction != p.{first}_prediction")
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        return join, where, tuple(value for _, value in tests)

    def page(
        self, number: int, size: int, *, decision: int | None = None,
        votes: int | None = None, row: int | None = None, sort: int = 0,
        descending: bool = False, disagreement: int | None = None,
        category: str | None = None, outlier: str | None = None,
    ) -> tuple[int, int, list[tuple]]:
        if not 0 <= sort < len(self.columns) or size <= 0:
            raise ValueError("Invalid result page or sort column.")
        join, where, values = self.query_filters(
            decision=decision, votes=votes, row=row, disagreement=disagreement,
            category=category, outlier=outlier,
        )
        direction = "DESC" if descending else "ASC"
        order = f"p.{self.columns[sort]} {direction}"
        if sort:
            order += f", p.row {direction}"
        with closing(sqlite3.connect(self.path)) as db:
            count = db.execute(f"SELECT count(*) FROM predictions p{join}{where}", values).fetchone()[0]
            pages = max(1, ceil(count / size))
            number = max(0, min(pages - 1, number))
            data = db.execute(
                f"SELECT p.* FROM predictions p{join}{where} ORDER BY {order} LIMIT ? OFFSET ?",
                (*values, size, number * size),
            ).fetchall()
        return number, pages, data
