"""Stream filtered predictions, optionally joining verified original CSV fields."""

import csv
import re
from collections.abc import Callable
from itertools import islice, zip_longest
from pathlib import Path
from tempfile import NamedTemporaryFile

from inadm.features.preprocessing import EXCLUDED_FEATURES
from inadm.inference.analysis import AnalysisCancelled
from inadm.inference.results import ResultStats, read_results
from inadm.sources.csv_source import CsvRecords, SourceReceipt

EXPORT_FILTERS = {
    "all": "All results",
    "anomaly": "Ensemble anomalies",
    "normal": "Ensemble normal",
    "unanimous": "Full agreement",
    "disagreement": "Disagreement",
    "all_anomaly": "All models predict anomaly",
    "all_normal": "All models predict normal",
}
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def export_count(stats: ResultStats, mode: str) -> int:
    return {
        "all": stats.total,
        "anomaly": stats.anomalies,
        "normal": stats.total - stats.anomalies,
        "unanimous": stats.unanimous,
        "disagreement": stats.disagreement,
        "all_anomaly": stats.vote_counts[-1],
        "all_normal": stats.vote_counts[0],
    }[mode]


def _matches(row: tuple, mode: str) -> bool:
    votes, count, decision, unanimous, disagreement = row[-5:]
    return {
        "all": True, "anomaly": decision == 1, "normal": decision == 0,
        "unanimous": unanimous == 1, "disagreement": disagreement == 1,
        "all_anomaly": votes == count, "all_normal": votes == 0,
    }[mode]


def spreadsheet_safe(value: str) -> str:
    """Escape untrusted textual cells that can be interpreted as formulas."""
    candidate = re.sub(r"^[\s\x00-\x1f\ufeff]+", "", value)
    if value.startswith(("\t", "\r", "\n")) or (
        candidate.startswith(("=", "+", "-", "@", "＝", "＋", "－", "＠"))
        and not _NUMBER.fullmatch(candidate)
    ):
        return "'" + value
    return value


def _same_file(left: Path, right: Path) -> bool:
    return left.resolve() == right.resolve() or (
        left.exists() and right.exists() and left.samefile(right)
    )


def export_filtered(
    results: Path, destination: Path, *, mode: str = "all",
    include_features: bool = False, receipt: SourceReceipt | None = None,
    legacy_model: str | None = None, batch_size: int = 2048,
    cancelled: Callable[[], bool] = lambda: False,
    progress: Callable[[int], None] = lambda _: None,
) -> int:
    """Write an atomic filtered export. Originals are aligned by logical row number."""
    if batch_size < 1 or mode not in EXPORT_FILTERS:
        raise ValueError("Invalid export filter or batch size.")
    original = Path(receipt.path) if receipt else None
    if _same_file(results, destination) or (original is not None and _same_file(original, destination)):
        raise ValueError("Choose an export path different from the source and saved predictions.")
    if include_features and (original is None or not original.is_file()):
        raise ValueError("Original traffic CSV is unavailable for this result.")

    output = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=destination.parent, delete=False
    )
    temporary = Path(output.name)
    try:
        with output, read_results(results, legacy_model) as (columns, _, records):
            writer = csv.writer(output)

            def write(header, pairs):
                writer.writerow((*columns, *header))
                selected = seen = 0
                while True:
                    if cancelled():
                        raise AnalysisCancelled
                    batch = list(islice(pairs, batch_size))
                    if not batch:
                        break
                    filtered = []
                    for row, raw in batch:
                        if row is None or raw is None:
                            raise ValueError("Original CSV and saved results have different row counts.")
                        if _matches(row, mode):
                            filtered.append((*row[:len(columns)], *(spreadsheet_safe(cell) for cell in raw)))
                    writer.writerows(filtered)
                    selected += len(filtered)
                    seen += len(batch)
                    progress(seen)
                return selected

            if include_features:
                source = CsvRecords(original)
                try:
                    with source.open() as (header, originals):
                        names = [
                            ("metadata__" if name in EXCLUDED_FEATURES else "feature__") + name
                            for name in header
                        ]
                        selected = write(names, zip_longest(records, originals))
                except (OSError, ValueError) as error:
                    raise ValueError(f"Cannot align original CSV with saved predictions: {error}") from error
                if source.receipt is None or source.receipt.sha256 != receipt.sha256:
                    raise ValueError("Original traffic CSV changed since analysis.")
            else:
                selected = write((), ((row, ()) for row in records))
        if cancelled():
            raise AnalysisCancelled
        temporary.replace(destination)
        return selected
    finally:
        temporary.unlink(missing_ok=True)
