"""INADM desktop interface. Inference and persistence run outside the widgets."""

import csv
import json
from datetime import datetime
from itertools import islice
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

from inadm.desktop.worker import AnalysisWorker
from inadm.inference.analysis import PREVIEW_ROWS, RESULT_COLUMNS, export_results
from inadm.inference.models import MODEL_FILES, MODEL_NAMES
from inadm.storage.history import HistoryEntry, HistoryStore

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


class MainWindow(QMainWindow):
    def __init__(self, data_dir: Path, settings: QSettings):
        super().__init__()
        self.data_dir = data_dir
        self.settings = settings
        self.history = HistoryStore(data_dir / "history.sqlite3")
        self.session = TemporaryDirectory(prefix="inadm-")
        self.worker: AnalysisWorker | None = None
        self.result_path: Path | None = None
        self.closing = False
        self.loaded: dict[tuple[Path, str], dict] = {}
        self.history_entries: list[HistoryEntry] = []

        self.setWindowTitle("INADM")
        self.resize(1060, 700)
        self.setMinimumSize(760, 520)
        self.setStyleSheet(STYLE)
        shell = QWidget()
        layout = QHBoxLayout(shell)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(180)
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
        self.navigation.setCurrentRow(0)

    def _page(self, title: str) -> QVBoxLayout:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(12)
        heading = QLabel(title)
        heading.setObjectName("title")
        layout.addWidget(heading)
        self.pages.addWidget(page)
        return layout

    def _build_dashboard(self) -> None:
        layout = self._page("Dashboard")
        description = QLabel("Intelligent Network Anomaly Detection Module")
        description.setObjectName("muted")
        layout.addWidget(description)
        self.dashboard = QLabel()
        self.dashboard.setTextFormat(Qt.TextFormat.PlainText)
        self.dashboard.setWordWrap(True)
        layout.addWidget(self.dashboard)
        layout.addStretch()

    def _build_analysis(self) -> None:
        layout = self._page("CSV Analysis")
        form = QFormLayout()
        file_row = QHBoxLayout()
        self.input_path = QLineEdit()
        self.input_path.setPlaceholderText("Path to a local CSV")
        file_row.addWidget(self.input_path, 1)
        file_row.addWidget(_button("Browse", self.choose_csv))
        form.addRow("Traffic CSV", file_row)
        self.model = QComboBox()
        for key, name in MODEL_NAMES.items():
            self.model.addItem(name, key)
        self.model.currentIndexChanged.connect(self._update_dashboard)
        form.addRow("Model", self.model)
        layout.addLayout(form)

        controls = QHBoxLayout()
        self.run_button = _button("Analyze", self.start_analysis)
        self.run_button.setObjectName("primary")
        self.cancel_button = _button("Cancel", self.cancel_analysis)
        self.cancel_button.setEnabled(False)
        self.export_button = _button("Export CSV", self.export)
        self.export_button.setEnabled(False)
        for button in (self.run_button, self.cancel_button, self.export_button):
            controls.addWidget(button)
        controls.addStretch()
        layout.addLayout(controls)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.hide()
        layout.addWidget(self.progress)
        self.status = QLabel("Choose a CSV and a model to start.")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.results = _table(("CSV row", "Anomaly score", "Prediction (1 = anomaly)"))
        layout.addWidget(self.results, 1)

    def _build_models(self) -> None:
        layout = self._page("Models")
        self.inventory = QPlainTextEdit()
        self.inventory.setReadOnly(True)
        layout.addWidget(self.inventory, 1)
        layout.addWidget(_button("Refresh", self.refresh_models))

    def _build_history(self) -> None:
        layout = self._page("History")
        self.history_table = _table(("ID", "Date and time", "File", "Model", "Rows", "Anomalies"))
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
        self.retain = QCheckBox("Keep prediction CSVs in local history")
        self.retain.setChecked(self.settings.value("retain", True, type=bool))
        form.addRow("Trusted model directory", self.models_dir)
        form.addRow("Reports directory", self.reports_dir)
        form.addRow("CSV rows per batch", self.batch_size)
        form.addRow(self.retain)
        layout.addLayout(form)
        notice = QLabel("Use model files you trained yourself or obtained from a trusted local source.")
        notice.setObjectName("muted")
        notice.setWordWrap(True)
        layout.addWidget(notice)
        layout.addWidget(_button("Save settings", self.save_settings))
        layout.addStretch()

    def _navigate(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        if index == 2:
            self.refresh_models()

    def save_settings(self) -> None:
        self.settings.setValue("models_dir", self.models_dir.text().strip() or "models")
        self.settings.setValue("reports_dir", self.reports_dir.text().strip() or "reports")
        self.settings.setValue("batch_size", self.batch_size.value())
        self.settings.setValue("retain", self.retain.isChecked())
        self.settings.sync()
        self.statusBar().showMessage("Settings saved.", 4000)

    def _configured_path(self, key: str, fallback: str) -> Path:
        return Path(self.settings.value(key, fallback, type=str)).expanduser().resolve()

    def _update_dashboard(self) -> None:
        text = f"Selected model: {self.model.currentText()}"
        if self.history_entries:
            last = self.history_entries[0]
            text += (
                f"\n\nLast analysis: {last.filename}\n"
                f"Model: {MODEL_NAMES.get(last.model, last.model)}\n"
                f"Normal: {last.total - last.anomalies:,}  |  Anomalies: {last.anomalies:,}"
            )
        else:
            text += "\n\nNo analyses recorded."
        self.dashboard.setText(text)

    def refresh_models(self) -> None:
        models_dir = self._configured_path("models_dir", "models")
        reports_dir = self._configured_path("reports_dir", "reports")
        blocks = []
        for key, name in MODEL_NAMES.items():
            missing = [filename for filename in MODEL_FILES[key]
                       if not (models_dir / filename).is_file()]
            if missing:
                state = "Missing: " + ", ".join(missing)
            elif (models_dir, key) in self.loaded:
                state = "Artifacts loaded successfully during this session"
            else:
                state = "Files available. Loaded when analysis starts."
            lines = [name, state]
            config = self.loaded.get((models_dir, key))
            if config is not None:
                lines.append("Artifact configuration: " + json.dumps(config, ensure_ascii=False))
            path = reports_dir / key / "metrics.json"
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
                metrics = report["test"]
                config = report["config"]
                if not isinstance(metrics, dict) or not isinstance(config, dict):
                    raise ValueError("Expected test metrics and configuration objects.")
                lines.append("Test metrics: " + json.dumps(metrics, ensure_ascii=False))
                lines.append("Report configuration: " + json.dumps(config, ensure_ascii=False))
            except FileNotFoundError:
                lines.append("No local metrics report.")
            except (OSError, ValueError, TypeError, KeyError) as error:
                lines.append(f"Cannot read report: {error}")
            blocks.append("\n".join(lines))
        self.inventory.setPlainText("\n\n".join(blocks))

    def refresh_history(self) -> None:
        self.history_entries = self.history.entries()
        _populate(self.history_table, [
            (entry.id, datetime.fromisoformat(entry.timestamp).astimezone().strftime("%Y-%m-%d %H:%M:%S"),
             entry.filename, MODEL_NAMES.get(entry.model, entry.model), entry.total, entry.anomalies)
            for entry in self.history_entries
        ])
        self._update_dashboard()

    def choose_csv(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(self, "Select traffic CSV", "", "CSV (*.csv)")
        if selected:
            self.input_path.setText(selected)

    def start_analysis(self) -> None:
        if self.worker is not None:
            return
        source = Path(self.input_path.text().strip()).expanduser()
        if not source.is_file():
            self.status.setText("Select an existing traffic CSV.")
            return
        keep = self.settings.value("retain", True, type=bool)
        output_dir = self.data_dir / "results" if keep else Path(self.session.name)
        self.worker = AnalysisWorker(
            source, self._configured_path("models_dir", "models"), self.model.currentData(),
            output_dir / f"{uuid4().hex}.csv", self.settings.value("batch_size", 2048, type=int),
            self.history, keep, self,
        )
        self.worker.model_loaded.connect(self._model_loaded)
        self.worker.progress.connect(self._analysis_progress)
        self.worker.completed.connect(self._analysis_done)
        self.worker.failed.connect(self._analysis_failed)
        self.worker.cancelled.connect(self._analysis_cancelled)
        self.worker.finished.connect(self._analysis_finished)

        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.open_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.model.setEnabled(False)
        self.progress.setRange(0, 0)
        self.progress.show()
        self.status.setText("Loading the selected model…")
        self.worker.start()

    @Slot(object)
    def _model_loaded(self, config: dict) -> None:
        self.loaded[self.worker.models_dir, self.worker.model] = config
        if self.navigation.currentRow() == 2:
            self.refresh_models()

    @Slot(int)
    def _analysis_progress(self, rows: int) -> None:
        if self.cancel_button.isEnabled():
            self.status.setText(f"Processed {rows:,} rows…")

    def cancel_analysis(self) -> None:
        if self.worker is not None:
            self.worker.requestInterruption()
            self.cancel_button.setEnabled(False)
            self.status.setText("Cancelling after the current batch…")

    @Slot(object, object)
    def _analysis_done(self, result, entry: HistoryEntry) -> None:
        self._show_result(result.path, result.preview, entry)
        self.refresh_history()
        if self.navigation.currentRow() == 2:
            self.refresh_models()

    @Slot(str)
    def _analysis_failed(self, error: str) -> None:
        self.status.setText(f"Analysis failed: {error}")

    @Slot()
    def _analysis_cancelled(self) -> None:
        self.status.setText("Analysis cancelled.")

    @Slot()
    def _analysis_finished(self) -> None:
        self.worker.deleteLater()
        self.worker = None
        self.progress.hide()
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.open_button.setEnabled(True)
        self.export_button.setEnabled(self.result_path is not None)
        self.model.setEnabled(True)
        if self.closing:
            QTimer.singleShot(0, self.close)

    def _show_result(self, path: Path, preview: list[tuple], entry: HistoryEntry) -> None:
        self.result_path = path
        _populate(self.results, preview)
        self.status.setText(
            f"{entry.filename} · {MODEL_NAMES.get(entry.model, entry.model)} · "
            f"{entry.total:,} rows · {entry.anomalies:,} anomalies. "
            f"Showing {len(preview):,} rows. Export includes every row."
        )

    def open_history(self, row: int | None = None, _column: int | None = None) -> None:
        if self.worker is not None:
            return
        if row is None or isinstance(row, bool):
            row = self.history_table.currentRow()
        if row < 0:
            return
        entry_id = self.history_table.item(row, 0).data(Qt.ItemDataRole.DisplayRole)
        entry = next(entry for entry in self.history_entries if entry.id == entry_id)
        try:
            if not entry.result_path:
                raise ValueError("This analysis has no saved result.")
            path = Path(entry.result_path)
            with path.open(encoding="utf-8", newline="") as source:
                reader = csv.reader(source)
                if tuple(next(reader, [])) != RESULT_COLUMNS:
                    raise ValueError("Invalid saved CSV header.")
                preview = [(int(row), float(score), int(label))
                           for row, score, label in islice(reader, PREVIEW_ROWS)]
        except (OSError, ValueError, csv.Error) as error:
            QMessageBox.warning(self, "Unable to open result", str(error))
            return
        self._show_result(path, preview, entry)
        self.export_button.setEnabled(True)
        self.navigation.setCurrentRow(1)

    def export(self) -> None:
        if self.result_path is None:
            return
        destination, _ = QFileDialog.getSaveFileName(self, "Export results", "predictions.csv", "CSV (*.csv)")
        if destination:
            try:
                export_results(self.result_path, Path(destination))
            except OSError as error:
                QMessageBox.warning(self, "Export failed", str(error))
            else:
                self.statusBar().showMessage("Results exported.", 4000)

    def closeEvent(self, event) -> None:
        if self.worker is not None:
            self.closing = True
            self.cancel_analysis()
            event.ignore()
            return
        self.session.cleanup()
        super().closeEvent(event)
