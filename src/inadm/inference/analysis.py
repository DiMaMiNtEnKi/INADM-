"""Stream predictions to disk without retaining the full input or output in memory."""

import csv
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from inadm.inference.models import Predictor
from inadm.sources.csv_source import DataSource

RESULT_COLUMNS = ("row", "anomaly_score", "prediction")
PREVIEW_ROWS = 1000


class AnalysisCancelled(Exception):
    """The user cancelled before the result was committed."""


@dataclass(frozen=True)
class AnalysisResult:
    path: Path
    total: int
    anomalies: int
    preview: list[tuple[int, float, int]]


def export_results(source: Path, destination: Path) -> None:
    """Copy a completed result without truncating an existing export on failure."""
    if source.resolve() == destination.resolve():
        return
    with NamedTemporaryFile(dir=destination.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        shutil.copyfile(source, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def analyze(
    source: DataSource,
    predictor: Predictor,
    destination: Path,
    *,
    batch_size: int,
    cancelled: Callable[[], bool],
    progress: Callable[[int], None],
) -> AnalysisResult:
    """Write the complete CSV and retain just the first page for display."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    total = anomalies = 0
    preview = []
    output = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=destination.parent, delete=False
    )
    temporary = Path(output.name)
    try:
        with output:
            writer = csv.writer(output)
            writer.writerow(RESULT_COLUMNS)
            for batch in source.batches(batch_size):
                if cancelled():
                    raise AnalysisCancelled
                result = predictor.predict(batch, batch_size=min(batch_size, 256))
                for row, (score, label) in enumerate(zip(result.scores, result.labels), start=total + 1):
                    record = (row, float(score), int(label))
                    writer.writerow(record)
                    if len(preview) < PREVIEW_ROWS:
                        preview.append(record)
                total += len(result.labels)
                anomalies += int(result.labels.sum())
                progress(total)
        if cancelled():
            raise AnalysisCancelled
        if not total:
            raise ValueError("The CSV contains no traffic records.")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return AnalysisResult(destination, total, anomalies, preview)
