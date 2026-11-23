"""Evaluate saved predictions and annotate their temporary index with verified labels."""

import csv
import hashlib
import sqlite3
from collections.abc import Callable
from contextlib import closing
from itertools import combinations, zip_longest
from pathlib import Path
from tempfile import NamedTemporaryFile

from inadm.inference.analysis import AnalysisCancelled
from inadm.inference.export import spreadsheet_safe
from inadm.sources.csv_source import CsvRecords, SourceReceipt
from inadm.storage.result_index import ResultIndex

EXPORTS = {
    "agreement": "Agreement summary",
    "metrics": "Ground-truth metrics",
    "categories": "Attack categories",
    "records": "Filtered disagreements",
}


def _ratio(part: int, total: int) -> float:
    return part / total if total else 0.0


def binary_metrics(tn: int, fp: int, fn: int, tp: int) -> tuple:
    """Confusion cells followed by accuracy, precision, recall, F1 and FPR."""
    return (
        tn, fp, fn, tp, _ratio(tp + tn, tn + fp + fn + tp), _ratio(tp, tp + fp),
        _ratio(tp, tp + fn), _ratio(2 * tp, 2 * tp + fp + fn), _ratio(fp, fp + tn),
    )


def _predictions(index: ResultIndex) -> dict[str, str]:
    return {**{key: f"{key}_prediction" for key in index.stats.by_model},
            "ensemble": "ensemble_prediction"}


def agreement_rows(index: ResultIndex, *, cancelled=lambda: False) -> list[tuple]:
    stats = index.stats
    models = tuple(stats.by_model)
    rows = [
        ("overall", name, count, _ratio(count, stats.total))
        for name, count in (("total", stats.total), ("unanimous", stats.unanimous),
                            ("disagreement", stats.disagreement))
    ]
    rows.extend(("votes", str(votes), count, _ratio(count, stats.total))
                for votes, count in enumerate(stats.vote_counts))
    pairs = [(f"{a} / {b}", f"{a}_prediction != {b}_prediction")
             for a, b in combinations(models, 2)]
    outliers = []
    if len(models) == 3:
        for model in models:
            first, second = (key for key in models if key != model)
            outliers.append((model, f"{first}_prediction = {second}_prediction "
                                    f"AND {model}_prediction != {first}_prediction"))
    expressions = pairs + outliers
    if expressions:
        with closing(sqlite3.connect(index.path)) as db:
            db.set_progress_handler(cancelled, 2000)
            values = db.execute("SELECT " + ", ".join(
                f"COALESCE(SUM({condition}), 0)" for _, condition in expressions
            ) + " FROM predictions").fetchone()
        for i, ((name, _), count) in enumerate(zip(expressions, values)):
            rows.append(("pair" if i < len(pairs) else "outlier", name, count,
                         _ratio(count, stats.total)))
    return rows


def annotate_source(
    index: ResultIndex, receipt: SourceReceipt, *,
    cancelled: Callable[[], bool], progress: Callable[[int], None],
) -> tuple[str, bool]:
    """Verify the source before parsing, then commit labels/categories only after rechecking."""
    path = Path(receipt.path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            if cancelled():
                raise AnalysisCancelled
            digest.update(chunk)
    if digest.hexdigest() != receipt.sha256:
        raise ValueError("Original traffic CSV changed since analysis.")

    source = CsvRecords(path)
    with closing(sqlite3.connect(index.path)) as db, db, source.open() as (header, records):
        db.execute("BEGIN")
        db.execute("DROP TABLE IF EXISTS source_annotations")
        db.execute("CREATE TABLE source_annotations (row INTEGER PRIMARY KEY, label INTEGER, category TEXT)")
        label = header.index("label") if "label" in header else None
        category = header.index("attack_cat") if "attack_cat" in header else None
        valid = label is not None
        indexed_rows = db.execute("SELECT row FROM predictions ORDER BY row")

        def annotated_rows():
            nonlocal valid
            for number, (prediction, raw) in enumerate(zip_longest(indexed_rows, records), 1):
                if prediction is None or raw is None or prediction[0] != number:
                    raise ValueError("Original CSV and saved predictions have different row counts.")
                if number % 2048 == 1:
                    if cancelled():
                        raise AnalysisCancelled
                    progress(number - 1)
                value = raw[label].strip() if label is not None else ""
                actual = int(value) if value in ("0", "1") else None
                valid = valid and actual is not None
                yield number, actual, raw[category] if category is not None else None

        db.executemany("INSERT INTO source_annotations VALUES (?, ?, ?)", annotated_rows())
        if source.receipt != receipt:
            raise ValueError("Original traffic CSV changed while it was being read.")
        if cancelled():
            raise AnalysisCancelled
        db.execute("CREATE INDEX source_category ON source_annotations(category)")
        if not valid:
            db.execute("UPDATE source_annotations SET label = NULL")
    state = "valid" if valid else ("invalid" if label is not None else "missing")
    return state, category is not None


METRIC_COLUMNS = ("model", "tn", "fp", "fn", "tp", "accuracy", "precision", "recall", "f1", "fpr")
CATEGORY_COLUMNS = (
    "category", "records", "disagreements", "disagreement_rate", "model", "errors", "error_rate",
)


def evaluation_rows(index: ResultIndex, *, cancelled=lambda: False) -> list[tuple]:
    predictions = _predictions(index)
    counts = ", ".join(
        f"SUM(a.label = {actual} AND p.{column} = {prediction})"
        for column in predictions.values()
        for actual, prediction in ((0, 0), (0, 1), (1, 0), (1, 1))
    )
    with closing(sqlite3.connect(index.path)) as db:
        db.set_progress_handler(cancelled, 2000)
        row = db.execute(
            f"SELECT COUNT(a.label), {counts} FROM predictions p JOIN source_annotations a USING(row)"
        ).fetchone()
    if row[0] == 0 or row[0] != index.stats.total:
        return []
    return [(model, *binary_metrics(*row[1 + 4 * i:5 + 4 * i]))
            for i, model in enumerate(predictions)]


def category_rows(index: ResultIndex, *, evaluate: bool, cancelled=lambda: False) -> list[tuple]:
    """Return summary rows; limit the widget data to the most frequent categories."""
    with closing(sqlite3.connect(index.path)) as db:
        db.execute("PRAGMA temp_store = FILE")
        db.set_progress_handler(cancelled, 2000)
        return list(_category_rows(db, index, evaluate, limit=200))


def _category_rows(db, index, evaluate, *, limit=None):
    predictions = _predictions(index)
    extra = "".join(f", SUM(a.label != p.{column})" for column in predictions.values()) if evaluate else ""
    sql = (
        f"SELECT a.category, COUNT(*), SUM(p.disagreement){extra} "
        "FROM source_annotations a JOIN predictions p USING(row) WHERE a.category IS NOT NULL "
        "GROUP BY a.category ORDER BY COUNT(*) DESC, a.category"
    )
    cursor = db.execute(sql) if limit is None else db.execute(sql + " LIMIT ?", (limit,))
    for category, total, disagreements, *errors in cursor:
        common = category, total, disagreements, _ratio(disagreements, total)
        if evaluate:
            for model, count in zip(predictions, errors):
                yield *common, model, count, _ratio(count, total)
        else:
            yield *common, "", None, None


def export_analytics(
    index: ResultIndex, destination: Path, kind: str, *, protected: tuple[Path, ...] = (),
    evaluate: bool = False, category: str | None = None, votes: int | None = None,
    outlier: str | None = None, cancelled: Callable[[], bool], progress: Callable[[int], None],
) -> int:
    if kind not in EXPORTS:
        raise ValueError("Unknown analytics export.")
    if destination.suffix.lower() != ".csv" or any(
        destination.resolve() == path.resolve()
        or (destination.exists() and path.exists() and destination.samefile(path))
        for path in (*protected, index.path)
    ):
        raise ValueError("Choose a separate CSV file for the analytics export.")
    output = NamedTemporaryFile(mode="w", newline="", encoding="utf-8",
                                dir=destination.parent, delete=False)
    temporary = Path(output.name)
    try:
        with output, closing(sqlite3.connect(index.path)) as db:
            db.set_progress_handler(cancelled, 2000)
            if kind == "agreement":
                columns = ("section", "name", "count", "rate")
                records = agreement_rows(index, cancelled=cancelled)
            elif kind == "metrics":
                columns, records = METRIC_COLUMNS, evaluation_rows(index, cancelled=cancelled) if evaluate else []
                if not records:
                    raise ValueError("Ground-truth evaluation is unavailable.")
            elif kind == "categories":
                columns, records = CATEGORY_COLUMNS, _category_rows(db, index, evaluate)
            else:
                columns = index.columns
                join, where, params = index.query_filters(
                    disagreement=1, category=category, votes=votes, outlier=outlier,
                )
                records = db.execute(f"SELECT p.* FROM predictions p{join}{where} ORDER BY p.row", params)
            writer = csv.writer(output)
            writer.writerow(columns)
            count = 0
            for count, record in enumerate(records, 1):
                if count % 2048 == 1:
                    if cancelled():
                        raise AnalysisCancelled
                    progress(count - 1)
                writer.writerow(spreadsheet_safe(value) if isinstance(value, str) else value
                                for value in record)
        if cancelled():
            raise AnalysisCancelled
        temporary.replace(destination)
        return count
    finally:
        temporary.unlink(missing_ok=True)
