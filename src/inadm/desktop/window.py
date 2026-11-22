"""INADM desktop interface. Inference and persistence run outside the widgets."""

import json
import math
import sqlite3
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from PySide6.QtCore import QSettings, Qt, QTimer, Slot
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QFormLayout,
    QFrame, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QMainWindow,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSpinBox,
    QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from inadm.desktop.charts import Chart
from inadm.desktop.worker import AnalysisWorker, TaskWorker
from inadm.inference.ensemble import STRATEGIES
from inadm.inference.export import EXPORT_FILTERS, export_count, export_filtered
from inadm.inference.models import MODEL_FILES, MODEL_NAMES
from inadm.storage.history import HistoryEntry, HistoryStore
from inadm.storage.result_index import ResultIndex

STYLE = """
QWidget { background: #141822; color: #e6ebf5; font-size: 14px; }
QFrame#sidebar { background: #10131c; border-right: 1px solid #2b3449; }
QLabel#title { font-size: 29px; font-weight: 700; }
QLabel#muted { color: #a8b5cb; }
QListWidget, QTableWidget, QPlainTextEdit, QLineEdit, QComboBox, QSpinBox {
    background: #1c2331; border: 1px solid #303c52; border-radius: 5px; padding: 5px;
    selection-background-color: #314d76; selection-color: #ffffff;
}
QListWidget { border: 0; }
QListWidget::item { padding: 11px; }
QHeaderView::section { background: #232d40; color: #dfe8f8; padding: 7px; border: 0; }
QPushButton { background: #273650; border: 1px solid #3b5070; border-radius: 5px;
              padding: 7px 13px; }
QPushButton:hover { background: #344d71; }
QPushButton#primary { background: #3563af; }
QPushButton:disabled { color: #8995ab; background: #202733; }
QProgressBar { background: #1c2331; border: 1px solid #303c52; border-radius: 5px; }
QProgressBar::chunk { background: #62a0ff; }
"""


def _button(text: str, action) -> QPushButton:
    button = QPushButton(text)
    button.clicked.connect(action)
    return button


def _table(headers: tuple[str, ...]) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    table.verticalHeader().hide()
    return table


def _populate(table: QTableWidget, rows: list[tuple], *, sortable: bool = True) -> None:
    table.setSortingEnabled(False)
    table.setRowCount(len(rows))
    for row, values in enumerate(rows):
        for column, value in enumerate(values):
            item = QTableWidgetItem()
            item.setData(Qt.ItemDataRole.DisplayRole, value)
            table.setItem(row, column, item)
    table.setSortingEnabled(sortable)


PAGE_SIZE = 200
METRIC_LABELS = {
    "f1": "F1", "precision": "Precision", "recall": "Recall",
    "roc_auc": "ROC-AUC", "false_positive_rate": "False positive rate",
}
SHORT_NAMES = {"isolation_forest": "IF", "random_forest": "RF", "autoencoder": "AE"}


def _plain(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


def _choices(values) -> QComboBox:
    box = QComboBox()
    for key, label in values.items():
        box.addItem(label, key)
    return box


def _model_checkboxes(keys: tuple[str, ...]) -> tuple[QHBoxLayout, dict[str, QCheckBox]]:
    layout = QHBoxLayout()
    boxes = {}
    for key, name in MODEL_NAMES.items():
        box = QCheckBox(name)
        box.setChecked(key in keys)
        layout.addWidget(box)
        boxes[key] = box
    layout.addStretch()
    return layout, boxes


def _selected(boxes: dict[str, QCheckBox]) -> tuple[str, ...]:
    return tuple(key for key, box in boxes.items() if box.isChecked())


class MainWindow(QMainWindow):
    def __init__(self, data_dir: Path, settings: QSettings):
        super().__init__()
        self.data_dir = data_dir
        self.settings = settings
        self.history = HistoryStore(data_dir / "history.sqlite3")
        self.session = TemporaryDirectory(prefix="inadm-")
        self.worker: TaskWorker | None = None
        self.result_path: Path | None = None
        self.result_index: ResultIndex | None = None
        self.result_entry: HistoryEntry | None = None
        self.latest: HistoryEntry | None = None
        self.closing = False
        self.loaded: dict[tuple[Path, str], dict] = {}
        self.history_entries: list[HistoryEntry] = []
        self.page_number = self.sort_column = 0
        self.descending = False

        self.setWindowTitle("INADM")
        self.resize(1250, 840)
        self.setMinimumSize(890, 660)
        self.setStyleSheet(STYLE)
        shell = QWidget()
        layout = QHBoxLayout(shell)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(170)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(14, 24, 14, 14)
        brand = QLabel("INADM")
        brand.setObjectName("title")
        sidebar_layout.addWidget(brand)
        self.navigation = QListWidget()
        self.navigation.addItems(["Dashboard", "CSV Analysis", "Models", "History", "Settings"])
        sidebar_layout.addWidget(self.navigation)
        layout.addWidget(sidebar)
        self.pages = QStackedWidget()
        layout.addWidget(self.pages, 1)
        self.setCentralWidget(shell)

        self._build_dashboard()
        self._build_analysis()
        self._build_models()
        self._build_history()
        self._build_settings()
        self.navigation.currentRowChanged.connect(self._navigate)
        self.refresh_history()
        self._sync_actions()
        self.navigation.setCurrentRow(0)

    def _page(self, title: str) -> QVBoxLayout:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(10)
        heading = QLabel(title)
        heading.setObjectName("title")
        layout.addWidget(heading)
        self.pages.addWidget(page)
        return layout

    def _build_dashboard(self) -> None:
        layout = self._page("Dashboard")
        layout.addWidget(_plain("Intelligent Network Anomaly Detection Module"))
        row = QHBoxLayout()
        self.cards = []
        for name in ("Total connections", "Normal", "Anomalies"):
            frame = QFrame()
            frame.setStyleSheet("QFrame { background: #1c2331; border-radius: 8px; }")
            card = QVBoxLayout(frame)
            card.addWidget(QLabel(name))
            value = QLabel("—")
            value.setStyleSheet("font-size: 26px; font-weight: 700;")
            card.addWidget(value)
            row.addWidget(frame)
            self.cards.append(value)
        layout.addLayout(row)
        self.dashboard = _plain()
        layout.addWidget(self.dashboard)
        self.active_selection = _plain()
        layout.addWidget(self.active_selection)
        self.distribution = Chart("Last analysis predictions")
        self.trend = Chart("Anomalies by completed analysis")
        charts = QHBoxLayout()
        charts.addWidget(self.distribution, 1)
        charts.addWidget(self.trend, 1)
        layout.addLayout(charts, 1)
        layout.addWidget(QLabel("Recent analyses"))
        self.recent = _table(("File", "Models", "Anomalies"))
        self.recent.setMaximumHeight(155)
        layout.addWidget(self.recent)

    def _defaults(self) -> tuple[str, ...]:
        value = self.settings.value("default_models", ",".join(MODEL_NAMES), type=str)
        return tuple(key for key in value.split(",") if key in MODEL_NAMES) or tuple(MODEL_NAMES)

    def _set_strategy(self, box: QComboBox) -> None:
        saved = self.settings.value("strategy", "majority", type=str)
        box.setCurrentIndex(max(0, box.findData(saved)))

    def _build_analysis(self) -> None:
        layout = self._page("CSV Analysis")
        form = QFormLayout()
        file_row = QHBoxLayout()
        self.input_path = QLineEdit()
        self.input_path.setPlaceholderText("Path to a local CSV")
        file_row.addWidget(self.input_path, 1)
        file_row.addWidget(_button("Browse", self.choose_csv))
        form.addRow("Traffic CSV", file_row)
        model_row, self.model_checks = _model_checkboxes(self._defaults())
        model_row.addWidget(_button("Select All", self.select_all))
        form.addRow("Models", model_row)
        self.strategy = _choices(STRATEGIES)
        self._set_strategy(self.strategy)
        self.strategy.currentIndexChanged.connect(self._show_active_selection)
        form.addRow("Voting", self.strategy)
        layout.addLayout(form)

        controls = QHBoxLayout()
        self.run_button = _button("Analyze", self.start_analysis)
        self.run_button.setObjectName("primary")
        self.cancel_button = _button("Cancel", self.cancel_analysis)
        self.cancel_button.setEnabled(False)
        controls.addWidget(self.run_button)
        controls.addWidget(self.cancel_button)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.hide()
        controls.addWidget(self.progress, 1)
        layout.addLayout(controls)
        self.status = _plain("Choose a CSV to start.")
        layout.addWidget(self.status)
        self.analysis_stats = _plain()
        layout.addWidget(self.analysis_stats)

        graphs = QHBoxLayout()
        self.model_predictions = Chart("Anomaly predictions by model")
        self.vote_distribution = Chart("Votes for anomaly")
        graphs.addWidget(self.model_predictions, 1)
        graphs.addWidget(self.vote_distribution, 1)
        layout.addLayout(graphs)

        filters = QHBoxLayout()
        self.decision_filter = _choices({None: "All predictions", 0: "Normal", 1: "Anomaly"})
        self.vote_filter = _choices({None: "Any vote count"})
        self.row_search = QLineEdit()
        self.row_search.setPlaceholderText("Find CSV row")
        self.row_search.setClearButtonEnabled(True)
        for widget in (self.decision_filter, self.vote_filter, self.row_search):
            filters.addWidget(widget)
        self.decision_filter.currentIndexChanged.connect(self._reset_page)
        self.vote_filter.currentIndexChanged.connect(self._reset_page)
        self.row_search.textChanged.connect(self._reset_page)
        layout.addLayout(filters)
        self.results = _table(())
        header = self.results.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setDefaultSectionSize(116)
        header.setSectionsClickable(True)
        header.sectionClicked.connect(self._sort_results)
        layout.addWidget(self.results, 1)
        page_row = QHBoxLayout()
        self.previous = _button("Previous", lambda: self._move_page(-1))
        self.next_page = _button("Next", lambda: self._move_page(1))
        self.page_label = QLabel("No results")
        for widget in (self.previous, self.page_label, self.next_page):
            page_row.addWidget(widget)
        page_row.addStretch()
        layout.addLayout(page_row)
        self.previous.setEnabled(False)
        self.next_page.setEnabled(False)

        export_row = QHBoxLayout()
        export_row.addWidget(QLabel("Export Results"))
        self.export_filter = _choices(EXPORT_FILTERS)
        self.export_filter.currentIndexChanged.connect(self._update_export)
        export_row.addWidget(self.export_filter)
        self.include_features = QCheckBox("Include original traffic features")
        self.include_features.setEnabled(False)
        export_row.addWidget(self.include_features)
        self.export_preview = QLabel("0 rows")
        export_row.addWidget(self.export_preview)
        self.export_button = _button("Export CSV", self.export)
        self.export_button.setEnabled(False)
        export_row.addWidget(self.export_button)
        layout.addLayout(export_row)
        for box in self.model_checks.values():
            box.toggled.connect(self._sync_actions)

    def _build_models(self) -> None:
        layout = self._page("Models")
        cards = QHBoxLayout()
        self.model_cards = {}
        for key, name in MODEL_NAMES.items():
            frame = QFrame()
            frame.setStyleSheet("QFrame { background: #1c2331; border-radius: 8px; }")
            card = QVBoxLayout(frame)
            card.addWidget(QLabel(name))
            self.model_cards[key] = _plain()
            card.addWidget(self.model_cards[key])
            cards.addWidget(frame, 1)
        layout.addLayout(cards)
        self.model_metric = _choices(METRIC_LABELS)
        self.model_metric.currentIndexChanged.connect(self._render_model_comparison)
        layout.addWidget(self.model_metric)
        self.report_metrics = {}
        self.model_comparison = Chart("Test F1 by model")
        layout.addWidget(self.model_comparison, 1)
        self.inventory = QPlainTextEdit()
        self.inventory.setReadOnly(True)
        layout.addWidget(self.inventory, 1)
        layout.addWidget(_button("Refresh", self.refresh_models))

    def _build_history(self) -> None:
        layout = self._page("History")
        self.history_table = _table(("ID", "Date and time", "File", "Models", "Voting", "Rows",
                                     "Anomalies", "Disagreements"))
        self.history_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.history_table.cellDoubleClicked.connect(self.open_history)
        layout.addWidget(self.history_table, 1)
        self.open_button = _button("Open saved result", self.open_history)
        layout.addWidget(self.open_button)

    def _build_settings(self) -> None:
        layout = self._page("Settings")
        form = QFormLayout()
        self.models_dir = QLineEdit(self.settings.value("models_dir", "models", type=str))
        self.reports_dir = QLineEdit(self.settings.value("reports_dir", "reports", type=str))
        self.batch_size = QSpinBox()
        self.batch_size.setRange(1, 100_000)
        self.batch_size.setValue(self.settings.value("batch_size", 2048, type=int))
        model_row, self.default_checks = _model_checkboxes(self._defaults())
        self.default_strategy = _choices(STRATEGIES)
        self._set_strategy(self.default_strategy)
        self.keep_history = QCheckBox("Record metadata in local history")
        self.keep_history.setChecked(self.settings.value("keep_history", True, type=bool))
        self.retain = QCheckBox("Keep prediction CSVs for reopening")
        self.retain.setChecked(self.settings.value("retain", True, type=bool))
        self.retain.setEnabled(self.keep_history.isChecked())
        self.keep_history.toggled.connect(self.retain.setEnabled)
        form.addRow("Trusted model directory", self.models_dir)
        form.addRow("Reports directory", self.reports_dir)
        form.addRow("Default models", model_row)
        form.addRow("Default voting", self.default_strategy)
        form.addRow("CSV rows per batch", self.batch_size)
        form.addRow(self.keep_history)
        form.addRow(self.retain)
        layout.addLayout(form)
        layout.addWidget(_plain("Load model artifacts only from trusted local sources."))
        layout.addWidget(_button("Save settings", self.save_settings))
        layout.addStretch()

    def _navigate(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        if index == 2:
            self.refresh_models()

    def select_all(self) -> None:
        for box in self.model_checks.values():
            box.setChecked(True)

    def save_settings(self) -> None:
        models = _selected(self.default_checks)
        if not models:
            self.statusBar().showMessage("Select at least one default model.", 5000)
            return
        for key, value in {
            "models_dir": self.models_dir.text().strip() or "models",
            "reports_dir": self.reports_dir.text().strip() or "reports",
            "batch_size": self.batch_size.value(),
            "retain": self.retain.isChecked(),
            "keep_history": self.keep_history.isChecked(),
            "default_models": ",".join(models),
            "strategy": self.default_strategy.currentData(),
        }.items():
            self.settings.setValue(key, value)
        self.settings.sync()
        self.statusBar().showMessage("Settings saved for future launches.", 4000)

    def _configured_path(self, key: str, fallback: str) -> Path:
        return Path(self.settings.value(key, fallback, type=str)).expanduser().resolve()

    @staticmethod
    def _model_labels(entry: HistoryEntry) -> str:
        return ", ".join(MODEL_NAMES.get(key, key) for key in entry.models)

    def _update_dashboard(self) -> None:
        last = self.latest or (self.history_entries[0] if self.history_entries else None)
        if last:
            normal = last.total - last.anomalies
            for card, value in zip(self.cards, (last.total, normal, last.anomalies)):
                card.setText(f"{value:,}")
            self.dashboard.setText(
                f"{last.filename} · {self._model_labels(last)} · "
                f"{STRATEGIES[last.strategy]} · {last.anomalies / max(1, last.total):.1%} anomalous"
            )
            self.distribution.bars([("Normal", normal), ("Anomaly", last.anomalies)])
        else:
            self.dashboard.setText("No analyses recorded.")
        self.trend.trend([(entry.id, entry.anomalies) for entry in reversed(self.history_entries[:20])])
        _populate(self.recent, [
            (entry.filename, self._model_labels(entry), entry.anomalies)
            for entry in self.history_entries[:4]
        ], sortable=False)

    def refresh_models(self) -> None:
        models_dir = self._configured_path("models_dir", "models")
        reports_dir = self._configured_path("reports_dir", "reports")
        blocks = []
        self.report_metrics = {}
        for key, name in MODEL_NAMES.items():
            missing = [filename for filename in MODEL_FILES[key]
                       if not (models_dir / filename).is_file()]
            config = self.loaded.get((models_dir, key))
            if missing:
                state = "Missing: " + ", ".join(missing)
            elif config is not None:
                state = "Artifacts loaded successfully during this session"
            else:
                state = "Available · loaded on analysis"
            lines = [name, state]
            card = [state]
            if config is not None:
                lines.append("Artifact configuration: " + json.dumps(config, default=str))
            try:
                report = json.loads((reports_dir / key / "metrics.json").read_text(encoding="utf-8"))
                metrics = report["test"]
                if not isinstance(metrics, dict) or not isinstance(report["config"], dict):
                    raise ValueError("Expected test metrics and configuration objects.")
                lines.append("Test metrics: " + json.dumps(metrics))
                lines.append("Report configuration: " + json.dumps(report["config"]))
                self.report_metrics[key] = {}
                for metric, label in METRIC_LABELS.items():
                    value = metrics.get(metric)
                    if type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1:
                        card.append(f"{label}  {value:.3f}")
                        self.report_metrics[key][metric] = value
            except FileNotFoundError:
                card.append("No local metrics report.")
            except (OSError, ValueError, TypeError, KeyError) as error:
                card.append(f"Cannot read report: {error}")
            self.model_cards[key].setText("\n".join(card))
            blocks.append("\n".join(lines))
        self.inventory.setPlainText("\n\n".join(blocks))
        self._render_model_comparison()

    def _render_model_comparison(self) -> None:
        metric = self.model_metric.currentData()
        self.model_comparison.set_title(f"Test {METRIC_LABELS[metric]} by model")
        values = [(SHORT_NAMES[key], metrics[metric]) for key, metrics in self.report_metrics.items()
                  if metric in metrics]
        self.model_comparison.bars(values, bound=1)

    def refresh_history(self) -> None:
        self.history_entries = self.history.entries()
        _populate(self.history_table, [
            (entry.id, datetime.fromisoformat(entry.timestamp).astimezone().strftime("%Y-%m-%d %H:%M:%S"),
             entry.filename, self._model_labels(entry), STRATEGIES[entry.strategy],
             entry.total, entry.anomalies, entry.disagreement)
            for entry in self.history_entries
        ])
        self._update_dashboard()

    def choose_csv(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(self, "Select traffic CSV", "", "CSV (*.csv)")
        if selected:
            self.input_path.setText(selected)

    def _index_path(self) -> Path:
        return Path(self.session.name) / f"{uuid4().hex}.sqlite3"

    def start_analysis(self) -> None:
        if self.worker is not None:
            return
        models = _selected(self.model_checks)
        source = Path(self.input_path.text().strip()).expanduser()
        if not models or not source.is_file():
            self.status.setText("Select at least one model and an existing traffic CSV.")
            return
        history = self.settings.value("keep_history", True, type=bool)
        keep = history and self.settings.value("retain", True, type=bool)
        output_dir = self.data_dir / "results" if keep else Path(self.session.name)
        worker = AnalysisWorker(
            source, self._configured_path("models_dir", "models"), models,
            output_dir / f"{uuid4().hex}.csv", self.settings.value("batch_size", 2048, type=int),
            self.history, keep, self, strategy=self.strategy.currentData(),
            record_history=history, index_path=self._index_path(),
        )
        worker.model_loaded.connect(self._model_loaded)
        self._start_worker(worker, self._analysis_done, "Loading selected models…")

    def _show_active_selection(self) -> None:
        active = ", ".join(MODEL_NAMES[key] for key in _selected(self.model_checks))
        self.active_selection.setText(
            f"Next analysis: {active or 'No models selected'} · {self.strategy.currentText()}"
        )

    def _sync_actions(self) -> None:
        self._show_active_selection()
        idle = self.worker is None
        self.run_button.setEnabled(idle and bool(_selected(self.model_checks)))
        self.open_button.setEnabled(idle)
        self.export_button.setEnabled(idle and self.result_path is not None)
        self.strategy.setEnabled(idle)
        for box in self.model_checks.values():
            box.setEnabled(idle)

    def _start_worker(self, worker: TaskWorker, complete, message: str) -> None:
        self.worker = worker
        worker.progress.connect(self._operation_progress)
        worker.completed.connect(complete)
        worker.failed.connect(self._operation_failed)
        worker.cancelled.connect(self._operation_cancelled)
        worker.finished.connect(self._operation_finished)
        self.cancel_button.setEnabled(True)
        self.progress.setRange(0, 0)
        self.progress.show()
        self.status.setText(message)
        self._sync_actions()
        worker.start()

    @Slot(object)
    def _model_loaded(self, loaded: tuple) -> None:
        key, config = loaded
        self.loaded[self.worker.models_dir, key] = config
        if self.navigation.currentRow() == 2:
            self.refresh_models()

    @Slot(int)
    def _operation_progress(self, rows: int) -> None:
        if self.cancel_button.isEnabled():
            self.status.setText(f"Processed {rows:,} rows…")

    def cancel_analysis(self) -> None:
        if self.worker is not None:
            self.worker.requestInterruption()
            self.cancel_button.setEnabled(False)
            self.status.setText("Cancelling…")

    @Slot(object, object)
    def _analysis_done(self, result, entry: HistoryEntry) -> None:
        self.latest = entry
        self._show_result(*result, entry)
        self.refresh_history()

    @Slot(str)
    def _operation_failed(self, error: str) -> None:
        self.status.setText(f"Operation failed: {error}")

    @Slot()
    def _operation_cancelled(self) -> None:
        self.status.setText("Operation cancelled.")

    @Slot()
    def _operation_finished(self) -> None:
        worker, self.worker = self.worker, None
        worker.wait()
        worker.deleteLater()
        self.progress.hide()
        self.cancel_button.setEnabled(False)
        self._sync_actions()
        if self.closing:
            QTimer.singleShot(0, self.close)

    def _show_result(self, path: Path, index: ResultIndex, entry: HistoryEntry) -> None:
        if self.result_index:
            self.result_index.path.unlink(missing_ok=True)
        if self.result_path and self.result_path.is_relative_to(Path(self.session.name)):
            self.result_path.unlink(missing_ok=True)
        self.result_path, self.result_index, self.result_entry = path, index, entry
        self.sort_column = self.page_number = 0
        self.descending = False
        self.decision_filter.setCurrentIndex(0)
        self.row_search.clear()
        self.vote_filter.blockSignals(True)
        self.vote_filter.clear()
        self.vote_filter.addItem("Any vote count", None)
        for count in range(len(index.stats.by_model) + 1):
            self.vote_filter.addItem(str(count), count)
        self.vote_filter.blockSignals(False)
        titles = {"row": "CSV row", "ensemble_prediction": "Ensemble", "model_count": "Models",
                  "votes_for_anomaly": "Votes", "unanimous": "Agreement", "disagreement": "Disagreement"}
        for key, short in SHORT_NAMES.items():
            titles[f"{key}_score"] = f"{short} score"
            titles[f"{key}_prediction"] = f"{short} prediction"
        self.results.setColumnCount(len(index.columns))
        self.results.setHorizontalHeaderLabels([titles[column] for column in index.columns])
        self.results.horizontalHeader().setSortIndicator(0, Qt.SortOrder.AscendingOrder)
        self.results.horizontalHeader().setSortIndicatorShown(True)
        self.status.setText(f"{entry.filename} · {index.stats.total:,} rows · {STRATEGIES[entry.strategy]}")
        stats = index.stats
        model_counts = "  ·  ".join(f"{MODEL_NAMES[key]}: {count:,}" for key, count in stats.by_model.items())
        self.analysis_stats.setText(
            f"Ensemble anomalies: {stats.anomalies:,} ({stats.anomalies / max(1, stats.total):.1%})"
            f"  ·  Agreement: {stats.unanimous:,}  ·  Disagreement: {stats.disagreement:,}\n{model_counts}"
        )
        self.model_predictions.bars([(SHORT_NAMES[key], count) for key, count in stats.by_model.items()])
        self.vote_distribution.bars([(str(key), count) for key, count in enumerate(stats.vote_counts)])
        can_join = bool(entry.metadata and entry.metadata.source)
        if not can_join:
            self.include_features.setChecked(False)
        self.include_features.setEnabled(can_join)
        self.include_features.setToolTip("" if can_join else "No verified source is available for this result.")
        self._update_export()
        self._load_page()

    def _reset_page(self) -> None:
        self.page_number = 0
        self._load_page()

    def _move_page(self, delta: int) -> None:
        self.page_number += delta
        self._load_page()

    def _sort_results(self, column: int) -> None:
        self.descending = not self.descending if self.sort_column == column else False
        self.sort_column = column
        order = Qt.SortOrder.DescendingOrder if self.descending else Qt.SortOrder.AscendingOrder
        self.results.horizontalHeader().setSortIndicator(column, order)
        self._reset_page()

    def _load_page(self) -> None:
        if self.result_index is None:
            return
        text = self.row_search.text().strip()
        row = None
        if text:
            row = int(text) if text.isascii() and text.isdecimal() and len(text) <= 18 else 0
        self.page_number, pages, records = self.result_index.page(
            self.page_number, PAGE_SIZE, decision=self.decision_filter.currentData(),
            votes=self.vote_filter.currentData(), row=row, sort=self.sort_column,
            descending=self.descending,
        )
        _populate(self.results, records, sortable=False)
        for index, record in enumerate(records):
            if record[-1]:
                self.results.item(index, len(record) - 1).setForeground(Qt.GlobalColor.yellow)
        self.page_label.setText(f"Page {self.page_number + 1:,} / {pages:,}")
        self.previous.setEnabled(self.page_number > 0)
        self.next_page.setEnabled(self.page_number + 1 < pages)

    def _update_export(self) -> None:
        if self.result_index is not None:
            count = export_count(self.result_index.stats, self.export_filter.currentData())
            self.export_preview.setText(f"{count:,} rows")

    def open_history(self, row: int | None = None, _column: int | None = None) -> None:
        if self.worker is not None:
            return
        if row is None or isinstance(row, bool):
            row = self.history_table.currentRow()
        if row < 0:
            return
        entry_id = self.history_table.item(row, 0).data(Qt.ItemDataRole.DisplayRole)
        entry = next(entry for entry in self.history_entries if entry.id == entry_id)
        if not entry.result_path or not Path(entry.result_path).is_file():
            self.statusBar().showMessage("This analysis has no available saved result.", 6000)
            return
        path = Path(entry.result_path)
        index_path = self._index_path()
        self.navigation.setCurrentRow(1)

        def action(cancelled, progress):
            index = ResultIndex.build(index_path, path, entry.model, cancelled=cancelled, progress=progress)
            return (path, index), entry

        self._start_worker(TaskWorker(action, self), self._history_opened, "Opening saved predictions…")

    @Slot(object, object)
    def _history_opened(self, result, entry: HistoryEntry) -> None:
        self._show_result(*result, entry)

    def export(self) -> None:
        if self.result_path is None or self.worker is not None:
            return
        destination, _ = QFileDialog.getSaveFileName(self, "Export results", "predictions.csv", "CSV (*.csv)")
        if not destination:
            return
        results, entry = self.result_path, self.result_entry
        mode, include = self.export_filter.currentData(), self.include_features.isChecked()
        batch_size = self.settings.value("batch_size", 2048, type=int)

        def action(cancelled, progress):
            count = export_filtered(
                results, Path(destination), mode=mode, include_features=include,
                receipt=entry.metadata.source if entry.metadata else None,
                legacy_model=entry.model, batch_size=batch_size,
                cancelled=cancelled, progress=progress,
            )
            return count, destination

        self._start_worker(TaskWorker(action, self), self._export_done, "Exporting predictions…")

    @Slot(object, object)
    def _export_done(self, count: int, destination: str) -> None:
        self.status.setText(f"Exported {count:,} rows to {destination}.")

    def closeEvent(self, event) -> None:
        if self.worker is not None:
            self.closing = True
            self.cancel_analysis()
            event.ignore()
            return
        self.session.cleanup()
        super().closeEvent(event)
