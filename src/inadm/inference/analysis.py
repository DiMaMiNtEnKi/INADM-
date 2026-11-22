"""Stream predictions to disk without retaining the full input or output in memory."""

import csv
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from inadm.inference.ensemble import STRATEGIES, predict_ensemble
from inadm.inference.models import Predictor
from inadm.inference.results import LEGACY_COLUMNS, ResultStats, result_columns
from inadm.sources.csv_source import DataSource

RESULT_COLUMNS = LEGACY_COLUMNS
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


@dataclass(frozen=True)
class EnsembleResult:
    path: Path
    stats: ResultStats


def analyze_ensemble(
    source: DataSource,
    predictors: Mapping[str, Predictor],
    destination: Path,
    *,
    strategy: str = "majority",
    batch_size: int,
    cancelled: Callable[[], bool],
    progress: Callable[[int], None],
) -> EnsembleResult:
    """Predict every input batch once per model and commit a full result atomically."""
    models = tuple(predictors)
    columns = result_columns(models)
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown voting strategy: {strategy}")
    stats = ResultStats.empty(models)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=destination.parent, delete=False
    )
    temporary = Path(output.name)
    try:
        with output:
            writer = csv.writer(output)
            writer.writerow(columns)
            for frame in source.batches(batch_size):
                if cancelled():
                    raise AnalysisCancelled
                batch = predict_ensemble(predictors, frame, strategy, batch_size=min(batch_size, 256))
                for index, (votes, decision) in enumerate(zip(batch.votes, batch.decisions)):
                    individual = tuple(
                        value for model in models
                        for value in (float(batch.models[model].scores[index]),
                                      int(batch.models[model].labels[index]))
                    )
                    agreed = int(votes in (0, len(models)))
                    row = (stats.total + 1, *individual, int(votes), len(models), int(decision),
                           agreed, 1 - agreed)
                    writer.writerow(row)
                    stats.add(row)
                progress(stats.total)
        if cancelled():
            raise AnalysisCancelled
        if not stats.total:
            raise ValueError("The CSV contains no traffic records.")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return EnsembleResult(destination, stats)
