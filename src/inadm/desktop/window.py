"""INADM desktop interface. Inference and persistence run outside the widgets."""

import json
import math
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from PySide6.QtCore import QSettings, Qt, QTimer, Slot
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QFormLayout,
    QFrame, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QMainWindow,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSpinBox,
    QStackedWidget, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from inadm.desktop.charts import Chart
from inadm.desktop.worker import AnalysisWorker, TaskWorker
from inadm.inference.ensemble import STRATEGIES
from inadm.inference.export import EXPORT_FILTERS, export_count, export_filtered
from inadm.inference.models import MODEL_FILES, MODEL_NAMES
from inadm.storage.disagreement import (
    CATEGORY_COLUMNS, EXPORTS, METRIC_COLUMNS, agreement_rows, annotate_source, category_rows,
    evaluation_rows, export_analytics,
)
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
            if isinstance(value, str):
                item.setToolTip(value)
            table.setItem(row, column, item)
    table.setSortingEnabled(sortable)


PAGE_SIZE = 200
DISAGREEMENT_PAGE = 5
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
        self.resource_root = data_dir
        location = Path(__file__).resolve()
        if not getattr(sys, "frozen", False) and len(location.parents) > 3:
            repo = location.parents[3]
            if (repo / "pyproject.toml").is_file() and location == repo / "src/inadm/desktop/window.py":
                self.resource_root = repo
        self.dis_attempted = False
        self.dis_has_categories = False
        self.dis_has_metrics = False
        self.dis_page = 0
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
        sidebar.setFixedWidth(228)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(14, 24, 14, 14)
        brand = QLabel("INADM")
        brand.setObjectName("title")
        sidebar_layout.addWidget(brand)
        self.navigation = QListWidget()
        self.navigation.addItems(["Dashboard", "CSV Analysis", "Models", "History", "Settings",
                                  "Model Disagreement Analysis"])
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
        self._build_disagreement()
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
        for name in ("Total connections", "Normal", "Anomalies", "Agreement"):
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
        self.distribution = Chart("Selected analysis predictions")
        self.trend = Chart("Anomalies by completed analysis")
        self.dashboard_votes = Chart("Votes for anomaly")
        charts = QHBoxLayout()
        charts.addWidget(self.distribution, 1)
        charts.addWidget(self.dashboard_votes, 1)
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
        self.results.cellDoubleClicked.connect(self._show_connection)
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
        page_row.addWidget(_button("Connection details", self._show_connection))
        page_row.addWidget(_button("Analyze disagreement", lambda: self.navigation.setCurrentRow(DISAGREEMENT_PAGE)))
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
        layout.addWidget(_plain("Saved experiment reports. Evaluation for the open CSV is on Model Disagreement Analysis."))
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
        buttons = QHBoxLayout()
        buttons.addWidget(self.open_button)
        self.open_disagreement = _button("Open disagreement analysis", lambda: self.open_history(disagreement=True))
        buttons.addWidget(self.open_disagreement)
        layout.addLayout(buttons)
        header = self.history_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        for column, width in enumerate((55, 175, 225, 260, 100, 85, 100, 110)):
            self.history_table.setColumnWidth(column, width)

    def _build_settings(self) -> None:
        layout = self._page("Settings")
        form = QFormLayout()
        self.models_dir = QLineEdit(self.settings.value("models_dir", "models", type=str))
        self.reports_dir = QLineEdit(self.settings.value("reports_dir", "reports", type=str))
        self.traffic_dir = QLineEdit(self.settings.value("data_dir", "data/raw", type=str))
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
        form.addRow("Traffic CSV directory", self.traffic_dir)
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
        elif index == DISAGREEMENT_PAGE:
            self._load_disagreement()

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
            "data_dir": self.traffic_dir.text().strip() or "data/raw",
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
        value = Path(self.settings.value(key, fallback, type=str)).expanduser()
        return (self.resource_root / value).resolve()

    @staticmethod
    def _model_labels(entry: HistoryEntry) -> str:
        return ", ".join(MODEL_NAMES.get(key, key) for key in entry.models)

    def _update_dashboard(self) -> None:
        last = self.latest or (self.history_entries[0] if self.history_entries else None)
        if last:
            normal = last.total - last.anomalies
            for card, value in zip(self.cards, (last.total, normal, last.anomalies)):
                card.setText(f"{value:,}")
            self.cards[3].setText(f"{(last.total - last.disagreement) / max(1, last.total):.1%}")
            self.dashboard.setText(
                f"{last.filename} · {self._model_labels(last)} · "
                f"{STRATEGIES[last.strategy]} · {last.anomalies / max(1, last.total):.1%} anomalous"
            )
            self.distribution.bars([("Normal", normal), ("Anomaly", last.anomalies)])
            votes = last.metadata.stats.vote_counts if last.metadata else [normal, last.anomalies]
            self.dashboard_votes.bars([(str(i), count) for i, count in enumerate(votes)])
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
        selected, _ = QFileDialog.getOpenFileName(
            self, "Select traffic CSV", str(self._configured_path("data_dir", "data/raw")), "CSV (*.csv)"
        )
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
        self.open_disagreement.setEnabled(idle)
        self._sync_disagreement_actions()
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
        self._message(message)
        self.dis_cancel.setEnabled(True)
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
            self._message(f"Processed {rows:,} rows…")

    def cancel_analysis(self) -> None:
        if self.worker is not None:
            self.worker.requestInterruption()
            self.cancel_button.setEnabled(False)
            self.dis_cancel.setEnabled(False)
            self._message("Cancelling…")

    @Slot(object, object)
    def _analysis_done(self, result, entry: HistoryEntry) -> None:
        self.latest = entry
        self._show_result(*result, entry)
        self.refresh_history()

    @Slot(str)
    def _operation_failed(self, error: str) -> None:
        self._message(f"Operation failed: {error}")

    @Slot()
    def _operation_cancelled(self) -> None:
        self._message("Operation cancelled.")

    @Slot()
    def _operation_finished(self) -> None:
        worker, self.worker = self.worker, None
        worker.wait()
        worker.deleteLater()
        self.progress.hide()
        self.cancel_button.setEnabled(False)
        self.dis_cancel.setEnabled(False)
        self._sync_actions()
        if self.closing:
            QTimer.singleShot(0, self.close)
        elif self.navigation.currentRow() == DISAGREEMENT_PAGE:
            self._load_disagreement()

    def _show_result(self, path: Path, index: ResultIndex, entry: HistoryEntry) -> None:
        if self.result_index:
            self.result_index.path.unlink(missing_ok=True)
        if self.result_path and self.result_path.is_relative_to(Path(self.session.name)):
            self.result_path.unlink(missing_ok=True)
        self.result_path, self.result_index, self.result_entry = path, index, entry
        self._reset_disagreement()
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
        for i, column in enumerate(index.columns):
            self.results.setColumnWidth(i, 94 if column == "row" else 124)
            if column.endswith("_score"):
                self.results.horizontalHeaderItem(i).setToolTip(
                    "Model-specific anomaly score. Scales differ across models."
                )
            elif column.endswith("_prediction"):
                self.results.horizontalHeaderItem(i).setToolTip("0 = normal, 1 = anomaly.")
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

    def open_history(self, row: int | None = None, _column: int | None = None, *,
                     disagreement: bool = False) -> None:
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
        if not disagreement:
            self.navigation.setCurrentRow(1)

        def action(cancelled, progress):
            index = ResultIndex.build(index_path, path, entry.model, cancelled=cancelled, progress=progress)
            return (path, index), entry

        self._start_worker(TaskWorker(action, self), self._history_opened, "Opening saved predictions…")
        if disagreement:
            self.navigation.setCurrentRow(DISAGREEMENT_PAGE)
            self.dis_status.setText("Opening saved predictions…")

    @Slot(object, object)
    def _history_opened(self, result, entry: HistoryEntry) -> None:
        self.latest = entry
        self._show_result(*result, entry)
        self._update_dashboard()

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

    def _message(self, text: str) -> None:
        if self.navigation.currentRow() == DISAGREEMENT_PAGE:
            self.dis_status.setText(text)
        else:
            self.status.setText(text)

    def _show_connection(self, row=None, _column=None) -> None:
        if row is None or isinstance(row, bool):
            row = self.results.currentRow()
        if row < 0:
            return
        details = "\n".join(
            f"{self.results.horizontalHeaderItem(i).text()}: {self.results.item(row, i).text()}"
            for i in range(self.results.columnCount())
        )
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Connection details")
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setText(details)
        dialog.exec()

    def _build_disagreement(self) -> None:
        layout = self._page("Model Disagreement Analysis")
        self.dis_status = _plain("Open a completed analysis or select a result from History.")
        layout.addWidget(self.dis_status)
        toolbar = QHBoxLayout()
        self.dis_evaluate = QCheckBox("Evaluate using source label (0/1)")
        self.dis_source = _button("Read verified source", self._read_disagreement_source)
        self.dis_cancel = _button("Cancel", self.cancel_analysis)
        self.dis_cancel.setEnabled(False)
        for widget in (self.dis_evaluate, self.dis_source, self.dis_cancel):
            toolbar.addWidget(widget)
        toolbar.addStretch()
        layout.addLayout(toolbar)

        tabs = QTabWidget()
        layout.addWidget(tabs, 1)
        overview = QWidget()
        overview_layout = QVBoxLayout(overview)
        self.dis_chart = Chart("Votes for anomaly")
        charts = QHBoxLayout()
        charts.addWidget(self.dis_chart, 1)
        self.dis_pairs = Chart("Pairwise disagreements")
        charts.addWidget(self.dis_pairs, 1)
        overview_layout.addLayout(charts)
        self.dis_summary = _table(("Group", "Metric", "Count", "Share (%)"))
        overview_layout.addWidget(self.dis_summary, 1)
        tabs.addTab(overview, "Agreement")

        cases = QWidget()
        cases_layout = QVBoxLayout(cases)
        filters = QHBoxLayout()
        self.dis_category = _choices({None: "All categories"})
        self.dis_votes = _choices({None: "Any vote count"})
        self.dis_outlier = _choices({None: "Any dissenting model"})
        for widget in (self.dis_category, self.dis_votes, self.dis_outlier):
            filters.addWidget(widget)
            widget.currentIndexChanged.connect(self._reset_dis_page)
        self.dis_only = QCheckBox("Disputed only")
        self.dis_only.setChecked(True)
        self.dis_only.toggled.connect(self._reset_dis_page)
        filters.addWidget(self.dis_only)
        cases_layout.addLayout(filters)
        self.dis_results = _table(())
        self.dis_results.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        cases_layout.addWidget(self.dis_results, 1)
        pagination = QHBoxLayout()
        self.dis_previous = _button("Previous", lambda: self._move_dis_page(-1))
        self.dis_next = _button("Next", lambda: self._move_dis_page(1))
        self.dis_page_label = QLabel("No results")
        self.dis_previous.setEnabled(False)
        self.dis_next.setEnabled(False)
        for widget in (self.dis_previous, self.dis_page_label, self.dis_next):
            pagination.addWidget(widget)
        cases_layout.addLayout(pagination)
        tabs.addTab(cases, "Disputed connections")

        self.dis_metrics = _table(tuple(name.upper() for name in METRIC_COLUMNS))
        self.dis_metrics.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        verified = QWidget()
        metrics_layout = QVBoxLayout(verified)
        metrics_layout.addWidget(self.dis_metrics, 1)
        matrix_row = QHBoxLayout()
        matrix_row.addWidget(QLabel("Confusion matrix model"))
        self.dis_matrix_key = _choices({})
        self.dis_matrix_key.currentIndexChanged.connect(self._update_matrix)
        matrix_row.addWidget(self.dis_matrix_key)
        matrix_row.addStretch()
        metrics_layout.addLayout(matrix_row)
        self.dis_matrix = _table(("Predicted normal", "Predicted anomaly"))
        self.dis_matrix.verticalHeader().show()
        self.dis_matrix.setMaximumHeight(104)
        metrics_layout.addWidget(self.dis_matrix)
        tabs.addTab(verified, "CSV ground truth")
        self.dis_categories = _table(("Category", "Records", "Disputed", "Disputed (%)",
                                      "Model", "Errors", "Errors (%)"))
        self.dis_categories.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        tabs.addTab(self.dis_categories, "Attack categories")

        footer = QHBoxLayout()
        self.dis_export_kind = _choices(EXPORTS)
        self.dis_export_kind.currentIndexChanged.connect(self._sync_disagreement_actions)
        self.dis_export = _button("Export analytics CSV", self._export_disagreement)
        footer.addWidget(self.dis_export_kind)
        footer.addWidget(self.dis_export)
        footer.addStretch()
        layout.addLayout(footer)

    def _sync_disagreement_actions(self) -> None:
        idle = self.worker is None
        receipt = self.result_entry and self.result_entry.metadata and self.result_entry.metadata.source
        self.dis_source.setEnabled(idle and bool(receipt))
        self.dis_evaluate.setEnabled(idle and bool(receipt))
        kind = self.dis_export_kind.currentData()
        available = (kind != "metrics" or self.dis_has_metrics) and (
            kind != "categories" or self.dis_has_categories
        )
        self.dis_export.setEnabled(idle and self.result_index is not None and available)

    @staticmethod
    def _fill_filter(widget: QComboBox, name: str, values) -> None:
        widget.blockSignals(True)
        widget.clear()
        widget.addItem(name, None)
        for key, label in values:
            widget.addItem(label, key)
        widget.blockSignals(False)

    def _reset_disagreement(self) -> None:
        self.dis_attempted = self.dis_has_categories = self.dis_has_metrics = False
        self.dis_page = 0
        self.dis_only.blockSignals(True)
        self.dis_only.setChecked(True)
        self.dis_only.blockSignals(False)
        for table in (self.dis_summary, self.dis_results, self.dis_metrics, self.dis_categories, self.dis_matrix):
            table.setRowCount(0)
        self._fill_filter(self.dis_category, "All categories", ())
        stats = self.result_index.stats
        self._fill_filter(self.dis_votes, "Any vote count",
                          [(i, str(i)) for i in range(len(stats.vote_counts))])
        outliers = stats.by_model if len(stats.by_model) == 3 else ()
        self._fill_filter(self.dis_outlier, "Any dissenting model",
                          [(model, MODEL_NAMES[model]) for model in outliers])
        self.dis_results.setColumnCount(len(self.result_index.columns))
        self.dis_results.setHorizontalHeaderLabels(
            [column.replace("_", " ") for column in self.result_index.columns]
        )
        self.dis_results.setColumnWidth(0, 85)
        self.dis_chart.bars([])
        self.dis_pairs.bars([])
        self.dis_matrix_key.clear()
        self.dis_status.setText(f"Open result: {self.result_entry.filename}")
        self._sync_disagreement_actions()

    def _load_disagreement(self) -> None:
        index = self.result_index
        if index is None or self.worker is not None or self.dis_attempted:
            return
        self.dis_attempted = True

        def action(cancelled, progress):
            return agreement_rows(index, cancelled=cancelled), None

        self._start_worker(TaskWorker(action, self), self._disagreement_ready, "Computing agreement…")

    @Slot(object, object)
    def _disagreement_ready(self, rows, _metadata) -> None:
        stats = self.result_index.stats
        _populate(self.dis_summary, [(group, key, count, round(rate * 100, 2))
                                     for group, key, count, rate in rows])
        self.dis_chart.bars([(str(i), count) for i, count in enumerate(stats.vote_counts)])
        self.dis_pairs.bars([
            ("/".join(SHORT_NAMES[model] for model in name.split(" / ")), count)
            for group, name, count, _ in rows if group == "pair"
        ])
        self.dis_status.setText(
            f"{self.result_entry.filename} · {stats.total:,} connections · "
            f"{stats.unanimous:,} unanimous · {stats.disagreement:,} disputed"
        )
        self._load_dis_page()

    def _reset_dis_page(self) -> None:
        self.dis_page = 0
        self._load_dis_page()

    def _move_dis_page(self, offset: int) -> None:
        self.dis_page += offset
        self._load_dis_page()

    def _dis_filters(self) -> dict:
        return {"category": self.dis_category.currentData(), "votes": self.dis_votes.currentData(),
                "outlier": self.dis_outlier.currentData()}

    def _load_dis_page(self) -> None:
        if self.result_index is None:
            return
        self.dis_page, count, rows = self.result_index.page(
            self.dis_page, PAGE_SIZE, disagreement=1 if self.dis_only.isChecked() else None,
            **self._dis_filters()
        )
        _populate(self.dis_results, rows, sortable=False)
        self.dis_page_label.setText(f"Page {self.dis_page + 1:,} / {count:,}")
        self.dis_previous.setEnabled(self.dis_page > 0)
        self.dis_next.setEnabled(self.dis_page + 1 < count)

    def _read_disagreement_source(self) -> None:
        if self.worker is not None or not (self.result_entry and self.result_entry.metadata):
            return
        receipt = self.result_entry.metadata.source
        if receipt is None:
            return
        index, evaluate = self.result_index, self.dis_evaluate.isChecked()
        self.dis_has_metrics = self.dis_has_categories = False
        self.dis_metrics.setRowCount(0)
        self.dis_matrix_key.clear()
        self.dis_categories.setRowCount(0)
        self._fill_filter(self.dis_category, "All categories", ())
        self._reset_dis_page()

        def action(cancelled, progress):
            try:
                state, categories = annotate_source(index, receipt, cancelled=cancelled, progress=progress)
            except FileNotFoundError as error:
                raise ValueError("Original CSV is unavailable. Agreement is still available.") from error
            enabled = evaluate and state == "valid"
            metrics = evaluation_rows(index, cancelled=cancelled) if enabled else []
            breakdown = category_rows(index, evaluate=enabled, cancelled=cancelled) if categories else []
            return (state, categories, metrics, breakdown), evaluate

        self._start_worker(TaskWorker(action, self), self._disagreement_source_ready, "Verifying source CSV…")

    @Slot(object, object)
    def _disagreement_source_ready(self, result, evaluate) -> None:
        state, self.dis_has_categories, metrics, breakdown = result
        self.dis_has_metrics = bool(metrics)
        self.dis_matrix_key.blockSignals(True)
        for model, tn, fp, fn, tp, *_ in metrics:
            self.dis_matrix_key.addItem(MODEL_NAMES.get(model, "Ensemble"), (tn, fp, fn, tp))
        self.dis_matrix_key.blockSignals(False)
        self._update_matrix()
        _populate(self.dis_metrics, [(*row[:5], *(round(value, 5) for value in row[5:]))
                                     for row in metrics])
        _populate(self.dis_categories, [
            (cat or "(empty)", total, disputed, round(rate * 100, 2), model,
             errors, round(error_rate * 100, 2) if error_rate is not None else None)
            for cat, total, disputed, rate, model, errors, error_rate in breakdown
        ])
        categories = dict.fromkeys(row[0] for row in breakdown)
        self._fill_filter(self.dis_category, "All categories",
                          [(key, key or "(empty)") for key in categories])
        if state == "missing":
            message = "No source label column. Agreement and available categories can still be explored."
        elif state == "invalid":
            message = "Source labels must all be 0 or 1. Ground-truth metrics are unavailable."
        elif evaluate:
            message = "Evaluated against verified source labels. Confusion matrix cells are TN, FP, FN, TP."
        else:
            message = "Verified source has valid labels. Enable evaluation and read it again to see metrics."
        self.dis_status.setText(message)

    def _update_matrix(self) -> None:
        values = self.dis_matrix_key.currentData()
        if values is None:
            self.dis_matrix.setRowCount(0)
            return
        tn, fp, fn, tp = values
        _populate(self.dis_matrix, [(tn, fp), (fn, tp)], sortable=False)
        self.dis_matrix.setVerticalHeaderLabels(("Actual normal", "Actual anomaly"))

    def _export_disagreement(self) -> None:
        if self.worker is not None or self.result_index is None:
            return
        kind = self.dis_export_kind.currentData()
        chosen, _ = QFileDialog.getSaveFileName(
            self, "Export analytics", f"{kind}.csv", "CSV (*.csv)"
        )
        if not chosen:
            return
        index, evaluate, filters = self.result_index, self.dis_has_metrics, self._dis_filters()
        protected = [self.result_path]
        if self.result_entry.metadata and self.result_entry.metadata.source:
            protected.append(Path(self.result_entry.metadata.source.path))
        for entry in self.history_entries:
            if entry.result_path:
                protected.append(Path(entry.result_path))
            if entry.metadata and entry.metadata.source:
                protected.append(Path(entry.metadata.source.path))
        models_dir = self._configured_path("models_dir", "models")
        protected.extend(models_dir / name for names in MODEL_FILES.values() for name in names)

        def action(cancelled, progress):
            count = export_analytics(
                index, Path(chosen), kind, protected=tuple(protected), evaluate=evaluate,
                cancelled=cancelled, progress=progress, **filters,
            )
            return count, chosen

        self._start_worker(TaskWorker(action, self), self._disagreement_exported, "Exporting analytics…")

    @Slot(object, object)
    def _disagreement_exported(self, count, path) -> None:
        self.dis_status.setText(f"Exported {count:,} rows to {path}.")
