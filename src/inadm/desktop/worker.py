"""Qt adapters for cancellable analysis, indexing, and export."""

from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from PySide6.QtCore import QThread, Signal

from inadm.desktop.diagnostics import record_error
from inadm.inference.analysis import AnalysisCancelled, analyze_ensemble
from inadm.inference.models import load_predictor
from inadm.sources.csv_source import CsvSource
from inadm.storage.history import AnalysisMetadata, HistoryEntry, HistoryStore
from inadm.storage.result_index import ResultIndex


class TaskWorker(QThread):
    progress = Signal(int)
    completed = Signal(object, object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, action=None, parent=None):
        super().__init__(parent)
        self.action = action
        self.last_progress = float("-inf")

    def report_progress(self, rows: int) -> None:
        now = monotonic()
        if now - self.last_progress >= 0.1:
            self.last_progress = now
            self.progress.emit(rows)

    def execute(self, cancelled, progress):
        return self.action(cancelled, progress)

    def run(self) -> None:
        try:
            result, metadata = self.execute(self.isInterruptionRequested, self.report_progress)
        except AnalysisCancelled:
            self.cancelled.emit()
        except Exception as error:
            if self.isInterruptionRequested():
                self.cancelled.emit()
            else:
                record_error(type(self).__name__, error)
                self.failed.emit(str(error))
        else:
            self.completed.emit(result, metadata)


class AnalysisWorker(TaskWorker):
    model_loaded = Signal(object)

    def __init__(
        self, source: Path, models_dir: Path, model: str | tuple[str, ...], destination: Path,
        batch_size: int, history: HistoryStore, retain_result: bool, parent=None,
        *, strategy: str = "majority", record_history: bool = True, index_path: Path | None = None,
    ):
        super().__init__(parent=parent)
        self.source = source
        self.models_dir = models_dir
        self.models = (model,) if isinstance(model, str) else model
        self.destination = destination
        self.batch_size = batch_size
        self.history = history
        self.retain_result = retain_result and record_history
        self.record_history = record_history
        self.index_path = index_path
        self.strategy = strategy

    def execute(self, cancelled, progress):
        predictors = {}
        for name in self.models:
            if cancelled():
                raise AnalysisCancelled
            predictors[name] = load_predictor(self.models_dir, name)
            self.model_loaded.emit((name, predictors[name].config))

        source = CsvSource(self.source)
        result = analyze_ensemble(
            source, predictors, self.destination, strategy=self.strategy,
            batch_size=self.batch_size, cancelled=cancelled, progress=progress,
        )
        try:
            index = None
            if self.index_path is not None:
                index = ResultIndex.build(self.index_path, result.path, cancelled=cancelled)
            if cancelled():
                raise AnalysisCancelled
            metadata = AnalysisMetadata(self.models, self.strategy, result.stats, source.receipt)
            values = (self.source.name, self.models[0], result.stats.total, result.stats.anomalies)
            if self.record_history:
                saved = result.path if self.retain_result else None
                entry = self.history.record(*values, saved, metadata=metadata)
            else:
                timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
                entry = HistoryEntry(0, timestamp, *values, None, metadata)
        except Exception:
            result.path.unlink(missing_ok=True)
            if self.index_path:
                self.index_path.unlink(missing_ok=True)
            raise
        return (result.path, index), entry
