"""Qt thread adapter for local batch analysis."""

from pathlib import Path
from time import monotonic

from PySide6.QtCore import QThread, Signal

from inadm.inference.analysis import AnalysisCancelled, analyze
from inadm.inference.models import load_predictor
from inadm.sources.csv_source import CsvSource
from inadm.storage.history import HistoryStore


class AnalysisWorker(QThread):
    model_loaded = Signal(object)
    progress = Signal(int)
    completed = Signal(object, object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self, source: Path, models_dir: Path, model: str, destination: Path,
        batch_size: int, history: HistoryStore, retain_result: bool, parent=None,
    ):
        super().__init__(parent)
        self.source = source
        self.models_dir = models_dir
        self.model = model
        self.destination = destination
        self.batch_size = batch_size
        self.history = history
        self.retain_result = retain_result

    def run(self) -> None:
        try:
            predictor = load_predictor(self.models_dir, self.model)
            self.model_loaded.emit(predictor.config)
            last_progress = 0.0

            def report_progress(rows: int) -> None:
                nonlocal last_progress
                now = monotonic()
                if now - last_progress >= 0.1:
                    last_progress = now
                    self.progress.emit(rows)

            result = analyze(
                CsvSource(self.source), predictor, self.destination,
                batch_size=self.batch_size, cancelled=self.isInterruptionRequested,
                progress=report_progress,
            )
            try:
                entry = self.history.record(
                    self.source.name, self.model, result.total, result.anomalies,
                    result.path if self.retain_result else None,
                )
            except Exception:
                result.path.unlink(missing_ok=True)
                raise
        except AnalysisCancelled:
            self.cancelled.emit()
        except Exception as error:
            self.failed.emit(str(error))
        else:
            self.completed.emit(result, entry)
