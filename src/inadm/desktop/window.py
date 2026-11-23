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
    QStackedWidget, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from inadm.desktop.charts import Chart
from inadm.desktop.paths import DesktopPaths
from inadm.desktop.localization import LANGUAGES, Diagnostic, Localizer, Phrase, language_code
from inadm.desktop.worker import AnalysisWorker, TaskWorker
from inadm.inference.ensemble import STRATEGIES
from inadm.inference.export import EXPORT_FILTERS, export_count, export_filtered
from inadm.inference.models import MODEL_FILES, MODEL_NAMES
from inadm.storage.disagreement import (
    EXPORTS, agreement_rows, annotate_source, category_rows,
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
        self.locale = Localizer(settings.value("language", "uk", type=str))
        self.report_snapshot = None
        self.dis_summary_rows = []
        self.dis_category_rows = []
        self.history = HistoryStore(data_dir / "history.sqlite3")
        temporary = data_dir / "tmp"
        temporary.mkdir(parents=True, exist_ok=True)
        self.session = TemporaryDirectory(prefix="inadm-", dir=temporary)
        self.worker: TaskWorker | None = None
        self.result_path: Path | None = None
        self.result_index: ResultIndex | None = None
        self.result_entry: HistoryEntry | None = None
        self.latest: HistoryEntry | None = None
        self.paths = DesktopPaths.for_data(data_dir)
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
        brand = self._label("INADM")
        brand.setObjectName("title")
        sidebar_layout.addWidget(brand)
        self.navigation = QListWidget()
        pages = ("Dashboard", "CSV Analysis", "Models", "History", "Settings", "Model Disagreement Analysis")
        self.navigation.addItems(pages)
        for index, name in enumerate(pages):
            self.locale.bind(self.navigation.item(index).setText, name)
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

    def _label(self, text: str) -> QLabel:
        label = QLabel()
        self.locale.bind(label.setText, text)
        return label

    def _plain(self, text: str = "") -> QLabel:
        label = _plain()
        self.locale.bind(label.setText, text)
        return label

    def _button(self, text: str, action) -> QPushButton:
        button = _button("", action)
        self.locale.bind(button.setText, text)
        return button

    def _check(self, text: str) -> QCheckBox:
        box = QCheckBox()
        self.locale.bind(box.setText, text)
        return box

    def _choices(self, values) -> QComboBox:
        box = _choices(values)
        for index, label in enumerate(values.values()):
            self.locale.bind(lambda text, i=index: box.setItemText(i, text), label)
        return box

    def _headers(self, table: QTableWidget, headers) -> None:
        labels = [self.locale.text(header) for header in headers]
        table.setHorizontalHeaderLabels(labels)
        for index, label in enumerate(labels):
            table.horizontalHeaderItem(index).setToolTip(label)

    def _table(self, headers: tuple[str, ...]) -> QTableWidget:
        table = _table(headers)
        if headers:
            self.locale.bind(lambda _: self._headers(table, headers), "")
        return table

    def _chart(self, name: str) -> Chart:
        chart = Chart("")
        self.locale.bind(chart.set_title, name)
        return chart

    def _tab(self, tabs, widget, name: str) -> None:
        index = tabs.addTab(widget, "")
        self.locale.bind(lambda text: tabs.setTabText(index, text), name)

    def _notice(self, message: str, duration: int) -> None:
        self.notice = message
        self.statusBar().showMessage(self.locale.text(message), duration)

    def _change_language(self) -> None:
        language = language_code(self.interface_language.currentData())
        self.locale.change(language)
        self.settings.setValue("language", language)
        self.settings.sync()
        self._show_active_selection()
        self._update_dashboard()
        self._render_history_language()
        if self.report_snapshot is not None:
            self._render_model_reports()
        else:
            self._render_model_comparison()
        if self.result_index is not None:
            self._result_headers()
        self._translate_dynamic_filters()
        self._render_disagreement_tables()
        if self.statusBar().currentMessage() and hasattr(self, "notice"):
            self.statusBar().showMessage(self.locale.text(self.notice), 4000)

    def _page(self, title: str) -> QVBoxLayout:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(10)
        heading = self._label(title)
        heading.setObjectName("title")
        layout.addWidget(heading)
        self.pages.addWidget(page)
        return layout

    def _build_dashboard(self) -> None:
        layout = self._page("Dashboard")
        layout.addWidget(self._plain("Intelligent Network Anomaly Detection Module"))
        row = QHBoxLayout()
        self.cards = []
        for name in ("Total connections", "Normal", "Anomalies", "Agreement"):
            frame = QFrame()
            frame.setStyleSheet("QFrame { background: #1c2331; border-radius: 8px; }")
            card = QVBoxLayout(frame)
            card.addWidget(self._label(name))
            value = self._label("—")
            value.setStyleSheet("font-size: 26px; font-weight: 700;")
            card.addWidget(value)
            row.addWidget(frame)
            self.cards.append(value)
        layout.addLayout(row)
        self.dashboard = self._plain()
        layout.addWidget(self.dashboard)
        self.active_selection = self._plain()
        layout.addWidget(self.active_selection)
        self.distribution = self._chart("Selected analysis predictions")
        self.trend = self._chart("Anomalies by completed analysis")
        self.dashboard_votes = self._chart("Votes for anomaly")
        charts = QHBoxLayout()
        charts.addWidget(self.distribution, 1)
        charts.addWidget(self.dashboard_votes, 1)
        charts.addWidget(self.trend, 1)
        layout.addLayout(charts, 1)
        layout.addWidget(self._label("Recent analyses"))
        self.recent = self._table(("File", "Models", "Anomalies"))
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
        self.locale.bind(self.input_path.setPlaceholderText, "Path to a local CSV")
        file_row.addWidget(self.input_path, 1)
        file_row.addWidget(self._button("Browse", self.choose_csv))
        form.addRow(self._label("Traffic CSV"), file_row)
        model_row, self.model_checks = _model_checkboxes(self._defaults())
        model_row.addWidget(self._button("Select All", self.select_all))
        form.addRow(self._label("Models"), model_row)
        self.strategy = self._choices(STRATEGIES)
        self._set_strategy(self.strategy)
        self.strategy.currentIndexChanged.connect(self._show_active_selection)
        form.addRow(self._label("Voting"), self.strategy)
        layout.addLayout(form)

        controls = QHBoxLayout()
        self.run_button = self._button("Analyze", self.start_analysis)
        self.run_button.setObjectName("primary")
        self.cancel_button = self._button("Cancel", self.cancel_analysis)
        self.cancel_button.setEnabled(False)
        controls.addWidget(self.run_button)
        controls.addWidget(self.cancel_button)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.hide()
        controls.addWidget(self.progress, 1)
        layout.addLayout(controls)
        self.status = self._plain("Choose a CSV to start.")
        layout.addWidget(self.status)
        self.analysis_stats = self._plain()
        layout.addWidget(self.analysis_stats)

        graphs = QHBoxLayout()
        self.model_predictions = self._chart("Anomaly predictions by model")
        self.vote_distribution = self._chart("Votes for anomaly")
        graphs.addWidget(self.model_predictions, 1)
        graphs.addWidget(self.vote_distribution, 1)
        layout.addLayout(graphs)

        filters = QHBoxLayout()
        self.decision_filter = self._choices({None: "All predictions", 0: "Normal", 1: "Anomaly"})
        self.vote_filter = self._choices({None: "Any vote count"})
        self.row_search = QLineEdit()
        self.locale.bind(self.row_search.setPlaceholderText, "Find CSV row")
        self.row_search.setClearButtonEnabled(True)
        for widget in (self.decision_filter, self.vote_filter, self.row_search):
            filters.addWidget(widget)
        self.decision_filter.currentIndexChanged.connect(self._reset_page)
        self.vote_filter.currentIndexChanged.connect(self._reset_page)
        self.row_search.textChanged.connect(self._reset_page)
        layout.addLayout(filters)
        self.results = self._table(())
        self.results.cellDoubleClicked.connect(self._show_connection)
        header = self.results.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setDefaultSectionSize(116)
        header.setSectionsClickable(True)
        header.sectionClicked.connect(self._sort_results)
        layout.addWidget(self.results, 1)
        page_row = QHBoxLayout()
        self.previous = self._button("Previous", lambda: self._move_page(-1))
        self.next_page = self._button("Next", lambda: self._move_page(1))
        self.page_label = self._label("No results")
        for widget in (self.previous, self.page_label, self.next_page):
            page_row.addWidget(widget)
        page_row.addStretch()
        page_row.addWidget(self._button("Connection details", self._show_connection))
        page_row.addWidget(self._button("Analyze disagreement", lambda: self.navigation.setCurrentRow(DISAGREEMENT_PAGE)))
        layout.addLayout(page_row)
        self.previous.setEnabled(False)
        self.next_page.setEnabled(False)

        export_row = QHBoxLayout()
        export_row.addWidget(self._label("Export Results"))
        self.export_filter = self._choices(EXPORT_FILTERS)
        self.export_filter.currentIndexChanged.connect(self._update_export)
        export_row.addWidget(self.export_filter)
        self.include_features = self._check("Include original traffic features")
        self.include_features.setEnabled(False)
        export_row.addWidget(self.include_features)
        self.export_preview = self._label("0 rows")
        export_row.addWidget(self.export_preview)
        self.export_button = self._button("Export CSV", self.export)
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
            card.addWidget(self._label(name))
            self.model_cards[key] = self._plain()
            card.addWidget(self.model_cards[key])
            cards.addWidget(frame, 1)
        layout.addLayout(cards)
        self.model_metric = self._choices(METRIC_LABELS)
        self.model_metric.currentIndexChanged.connect(self._render_model_comparison)
        layout.addWidget(self.model_metric)
        self.report_metrics = {}
        self.model_comparison = self._chart("Test F1 by model")
        layout.addWidget(self.model_comparison, 1)
        layout.addWidget(self._plain("Saved experiment reports. Evaluation for the open CSV is on Model Disagreement Analysis."))
        self.inventory = QPlainTextEdit()
        self.inventory.setReadOnly(True)
        layout.addWidget(self.inventory, 1)
        layout.addWidget(self._button("Refresh", self.refresh_models))

    def _build_history(self) -> None:
        layout = self._page("History")
        self.history_table = self._table(("ID", "Date and time", "File", "Models", "Voting", "Rows",
                                     "Anomalies", "Disagreements"))
        self.history_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.history_table.cellDoubleClicked.connect(self.open_history)
        layout.addWidget(self.history_table, 1)
        self.open_button = self._button("Open saved result", self.open_history)
        buttons = QHBoxLayout()
        buttons.addWidget(self.open_button)
        self.open_disagreement = self._button("Open disagreement analysis", lambda: self.open_history(disagreement=True))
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
        self.default_strategy = self._choices(STRATEGIES)
        self._set_strategy(self.default_strategy)
        self.interface_language = _choices(LANGUAGES)
        self.interface_language.setCurrentIndex(self.interface_language.findData(self.locale.language))
        self.interface_language.currentIndexChanged.connect(self._change_language)
        self.keep_history = self._check("Record metadata in local history")
        self.keep_history.setChecked(self.settings.value("keep_history", True, type=bool))
        self.retain = self._check("Keep prediction CSVs for reopening")
        self.retain.setChecked(self.settings.value("retain", True, type=bool))
        self.retain.setEnabled(self.keep_history.isChecked())
        self.keep_history.toggled.connect(self.retain.setEnabled)
        form.addRow(self._label("Interface language"), self.interface_language)
        model_directory = QHBoxLayout()
        model_directory.addWidget(self.models_dir, 1)
        model_directory.addWidget(self._button("Browse", self._choose_models_dir))
        form.addRow(self._label("Trusted model directory"), model_directory)
        form.addRow(self._label("Reports directory"), self.reports_dir)
        form.addRow(self._label("Traffic CSV directory"), self.traffic_dir)
        form.addRow(self._label("Default models"), model_row)
        form.addRow(self._label("Default voting"), self.default_strategy)
        form.addRow(self._label("CSV rows per batch"), self.batch_size)
        form.addRow(self.keep_history)
        form.addRow(self.retain)
        layout.addLayout(form)
        layout.addWidget(self._plain("Load model artifacts only from trusted local sources."))
        layout.addWidget(self._button("Save settings", self.save_settings))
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
            self._notice("Select at least one default model.", 5000)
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
        self._notice("Settings saved for future launches.", 4000)

    def _choose_models_dir(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self, self.locale.text("Trusted model directory"),
            str(self.paths.configured(self.models_dir.text().strip() or "models")),
            options=QFileDialog.Option.DontUseNativeDialog,
        )
        if selected:
            self.models_dir.setText(selected)

    def _configured_path(self, key: str, fallback: str) -> Path:
        return self.paths.configured(self.settings.value(key, fallback, type=str))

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
            self.locale.bind(
                self.dashboard.setText, "{filename} · {models} · {strategy} · {rate:.1%} anomalous",
                filename=last.filename, models=self._model_labels(last),
                strategy=Phrase(STRATEGIES[last.strategy]), rate=last.anomalies / max(1, last.total),
            )
            self.distribution.bars([(self.locale.text("Normal"), normal),
                                    (self.locale.text("Anomaly"), last.anomalies)])
            votes = last.metadata.stats.vote_counts if last.metadata else [normal, last.anomalies]
            self.dashboard_votes.bars([(str(i), count) for i, count in enumerate(votes)])
        else:
            self.locale.bind(self.dashboard.setText, "No analyses recorded.")
        self.trend.trend([(entry.id, entry.anomalies) for entry in reversed(self.history_entries[:20])])
        _populate(self.recent, [
            (entry.filename, self._model_labels(entry), entry.anomalies)
            for entry in self.history_entries[:4]
        ], sortable=False)

    def refresh_models(self) -> None:
        models_dir = self._configured_path("models_dir", "models")
        reports_dir = self._configured_path("reports_dir", "reports")
        self.report_snapshot = {}
        for key in MODEL_NAMES:
            missing = [filename for filename in MODEL_FILES[key]
                       if not (models_dir / filename).is_file()]
            config = self.loaded.get((models_dir, key))
            report = None
            issue = None
            try:
                report = json.loads((reports_dir / key / "metrics.json").read_text(encoding="utf-8"))
                if not isinstance(report["test"], dict) or not isinstance(report["config"], dict):
                    raise ValueError("Expected test metrics and configuration objects.")
            except FileNotFoundError:
                issue = "No local metrics report."
            except (OSError, ValueError, TypeError, KeyError) as error:
                issue = Diagnostic(str(error))
            self.report_snapshot[key] = missing, config, report, issue
        self._render_model_reports()

    def _render_model_reports(self) -> None:
        tr = self.locale.text
        blocks = []
        self.report_metrics = {}
        for key, (missing, config, report, issue) in self.report_snapshot.items():
            if missing:
                state = tr("Missing: {files}", files=", ".join(missing))
            elif config is not None:
                state = tr("Artifacts loaded successfully during this session")
            else:
                state = tr("Available · loaded on analysis")
            lines = [MODEL_NAMES[key], state]
            card = [state]
            if config is not None:
                lines.append(tr("Artifact configuration: {data}", data=json.dumps(config, default=str)))
            if isinstance(issue, Diagnostic):
                card.append(tr("Cannot read report: {error}", error=issue))
            elif issue:
                card.append(tr(issue))
            else:
                metrics = report["test"]
                lines.append(tr("Test metrics: {data}", data=json.dumps(metrics)))
                lines.append(tr("Report configuration: {data}", data=json.dumps(report["config"])))
                self.report_metrics[key] = {}
                for metric, label in METRIC_LABELS.items():
                    value = metrics.get(metric)
                    if type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1:
                        card.append(f"{tr(label)}  {value:.3f}")
                        self.report_metrics[key][metric] = value
            self.model_cards[key].setText("\n".join(card))
            blocks.append("\n".join(lines))
        self.inventory.setPlainText("\n\n".join(blocks))
        self._render_model_comparison()

    def _render_model_comparison(self) -> None:
        metric = self.model_metric.currentData()
        self.locale.bind(self.model_comparison.set_title, "Test {metric} by model",
                         metric=Phrase(METRIC_LABELS[metric]))
        values = [(SHORT_NAMES[key], metrics[metric]) for key, metrics in self.report_metrics.items()
                  if metric in metrics]
        self.model_comparison.bars(values, bound=1)

    def refresh_history(self) -> None:
        self.history_entries = self.history.entries()
        _populate(self.history_table, [
            (entry.id, datetime.fromisoformat(entry.timestamp).astimezone().strftime("%Y-%m-%d %H:%M:%S"),
             entry.filename, self._model_labels(entry), self.locale.text(STRATEGIES[entry.strategy]),
             entry.total, entry.anomalies, entry.disagreement)
            for entry in self.history_entries
        ])
        self._update_dashboard()

    def _render_history_language(self) -> None:
        entries = {entry.id: entry for entry in self.history_entries}
        table = self.history_table
        sorting = table.isSortingEnabled()
        table.setSortingEnabled(False)
        for row in range(table.rowCount()):
            entry = entries[table.item(row, 0).data(Qt.ItemDataRole.DisplayRole)]
            item = table.item(row, 4)
            text = self.locale.text(STRATEGIES[entry.strategy])
            item.setText(text)
            item.setToolTip(text)
        table.setSortingEnabled(sorting)

    def choose_csv(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self, self.locale.text("Select traffic CSV"), str(self._configured_path("data_dir", "data/raw")),
            "CSV (*.csv)", options=QFileDialog.Option.DontUseNativeDialog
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
            self.locale.bind(self.status.setText, "Select at least one model and an existing traffic CSV.")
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
        self.locale.bind(
            self.active_selection.setText, "Next analysis: {models} · {strategy}",
            models=active or Phrase("No models selected"),
            strategy=Phrase(STRATEGIES[self.strategy.currentData()]),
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
            self._message("Processed {rows:,} rows…", rows=rows)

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
        self._message("Operation failed: {error}", error=Diagnostic(error))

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
        self.vote_filter.addItem(self.locale.text("Any vote count"), None)
        for count in range(len(index.stats.by_model) + 1):
            self.vote_filter.addItem(str(count), count)
        self.vote_filter.blockSignals(False)
        self.results.setColumnCount(len(index.columns))
        for i, column in enumerate(index.columns):
            self.results.setColumnWidth(i, 94 if column == "row" else 124)
        self._result_headers()
        self.results.horizontalHeader().setSortIndicator(0, Qt.SortOrder.AscendingOrder)
        self.results.horizontalHeader().setSortIndicatorShown(True)
        self.locale.bind(
            self.status.setText, "{filename} · {total:,} rows · {strategy}",
            filename=entry.filename, total=index.stats.total, strategy=Phrase(STRATEGIES[entry.strategy]),
        )
        stats = index.stats
        model_counts = "  ·  ".join(f"{MODEL_NAMES[key]}: {count:,}" for key, count in stats.by_model.items())
        self.locale.bind(
            self.analysis_stats.setText,
            "Ensemble anomalies: {anomalies:,} ({rate:.1%}) · Agreement: {unanimous:,} · Disagreement: {disputed:,}\n{models}",
            anomalies=stats.anomalies, rate=stats.anomalies / max(1, stats.total),
            unanimous=stats.unanimous, disputed=stats.disagreement, models=model_counts,
        )
        self.model_predictions.bars([(SHORT_NAMES[key], count) for key, count in stats.by_model.items()])
        self.vote_distribution.bars([(str(key), count) for key, count in enumerate(stats.vote_counts)])
        can_join = bool(entry.metadata and entry.metadata.source)
        if not can_join:
            self.include_features.setChecked(False)
        self.include_features.setEnabled(can_join)
        self.locale.bind(self.include_features.setToolTip,
                         "" if can_join else "No verified source is available for this result.")
        self._update_export()
        self._load_page()

    def _result_headers(self) -> None:
        titles = {"row": "CSV row", "ensemble_prediction": "Ensemble", "model_count": "Models",
                  "votes_for_anomaly": "Votes", "unanimous": "Agreement", "disagreement": "Disagreement"}
        for key, short in SHORT_NAMES.items():
            titles[f"{key}_score"] = f"{short} score"
            titles[f"{key}_prediction"] = f"{short} prediction"
        columns = self.result_index.columns
        headers = [titles[column] for column in columns]
        self._headers(self.results, headers)
        self._headers(self.dis_results, headers)
        for table in (self.results, self.dis_results):
            for index, column in enumerate(columns):
                header = table.horizontalHeaderItem(index)
                if column.endswith("_score"):
                    header.setToolTip(self.locale.text("Model-specific anomaly score. Scales differ across models."))
                elif column.endswith("_prediction"):
                    header.setToolTip(self.locale.text("0 = normal, 1 = anomaly."))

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
        self.locale.bind(self.page_label.setText, "Page {number:,} / {pages:,}",
                         number=self.page_number + 1, pages=pages)
        self.previous.setEnabled(self.page_number > 0)
        self.next_page.setEnabled(self.page_number + 1 < pages)

    def _update_export(self) -> None:
        if self.result_index is not None:
            count = export_count(self.result_index.stats, self.export_filter.currentData())
            self.locale.bind(self.export_preview.setText, "{count:,} rows", count=count)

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
            self._notice("This analysis has no available saved result.", 6000)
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
            self.locale.bind(self.dis_status.setText, "Opening saved predictions…")

    @Slot(object, object)
    def _history_opened(self, result, entry: HistoryEntry) -> None:
        self.latest = entry
        self._show_result(*result, entry)
        self._update_dashboard()

    def export(self) -> None:
        if self.result_path is None or self.worker is not None:
            return
        destination, _ = QFileDialog.getSaveFileName(self, self.locale.text("Export results"), "predictions.csv", "CSV (*.csv)",
            options=QFileDialog.Option.DontUseNativeDialog)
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
        self.locale.bind(self.status.setText, "Exported {count:,} rows to {path}.",
                         count=count, path=destination)

    def closeEvent(self, event) -> None:
        if self.worker is not None:
            self.closing = True
            self.cancel_analysis()
            event.ignore()
            return
        self.session.cleanup()
        super().closeEvent(event)

    def _message(self, text: str, **values) -> None:
        label = self.dis_status if self.navigation.currentRow() == DISAGREEMENT_PAGE else self.status
        self.locale.bind(label.setText, text, **values)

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
        dialog.setWindowTitle(self.locale.text("Connection details"))
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setText(details)
        dialog.exec()

    def _build_disagreement(self) -> None:
        layout = self._page("Model Disagreement Analysis")
        self.dis_status = self._plain("Open a completed analysis or select a result from History.")
        layout.addWidget(self.dis_status)
        toolbar = QHBoxLayout()
        self.dis_evaluate = self._check("Evaluate using source label (0/1)")
        self.dis_source = self._button("Read verified source", self._read_disagreement_source)
        self.dis_cancel = self._button("Cancel", self.cancel_analysis)
        self.dis_cancel.setEnabled(False)
        for widget in (self.dis_evaluate, self.dis_source, self.dis_cancel):
            toolbar.addWidget(widget)
        toolbar.addStretch()
        layout.addLayout(toolbar)

        tabs = QTabWidget()
        layout.addWidget(tabs, 1)
        overview = QWidget()
        overview_layout = QVBoxLayout(overview)
        self.dis_chart = self._chart("Votes for anomaly")
        charts = QHBoxLayout()
        charts.addWidget(self.dis_chart, 1)
        self.dis_pairs = self._chart("Pairwise disagreements")
        charts.addWidget(self.dis_pairs, 1)
        overview_layout.addLayout(charts)
        self.dis_summary = self._table(("Group", "Metric", "Count", "Share (%)"))
        overview_layout.addWidget(self.dis_summary, 1)
        self._tab(tabs, overview, "Agreement")

        cases = QWidget()
        cases_layout = QVBoxLayout(cases)
        filters = QHBoxLayout()
        self.dis_category = self._choices({None: "All categories"})
        self.dis_votes = self._choices({None: "Any vote count"})
        self.dis_outlier = self._choices({None: "Any dissenting model"})
        for widget in (self.dis_category, self.dis_votes, self.dis_outlier):
            filters.addWidget(widget)
            widget.currentIndexChanged.connect(self._reset_dis_page)
        self.dis_only = self._check("Disputed only")
        self.dis_only.setChecked(True)
        self.dis_only.toggled.connect(self._reset_dis_page)
        filters.addWidget(self.dis_only)
        cases_layout.addLayout(filters)
        self.dis_results = self._table(())
        self.dis_results.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        cases_layout.addWidget(self.dis_results, 1)
        pagination = QHBoxLayout()
        self.dis_previous = self._button("Previous", lambda: self._move_dis_page(-1))
        self.dis_next = self._button("Next", lambda: self._move_dis_page(1))
        self.dis_page_label = self._label("No results")
        self.dis_previous.setEnabled(False)
        self.dis_next.setEnabled(False)
        for widget in (self.dis_previous, self.dis_page_label, self.dis_next):
            pagination.addWidget(widget)
        cases_layout.addLayout(pagination)
        self._tab(tabs, cases, "Disputed connections")

        self.dis_metrics = self._table(("Model", "TN", "FP", "FN", "TP", "Accuracy",
                                        "Precision", "Recall", "F1", "FPR"))
        self.dis_metrics.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        verified = QWidget()
        metrics_layout = QVBoxLayout(verified)
        metrics_layout.addWidget(self.dis_metrics, 1)
        matrix_row = QHBoxLayout()
        matrix_row.addWidget(self._label("Confusion matrix model"))
        self.dis_matrix_key = self._choices({})
        self.dis_matrix_key.currentIndexChanged.connect(self._update_matrix)
        matrix_row.addWidget(self.dis_matrix_key)
        matrix_row.addStretch()
        metrics_layout.addLayout(matrix_row)
        self.dis_matrix = self._table(("Predicted normal", "Predicted anomaly"))
        self.dis_matrix.verticalHeader().show()
        self.dis_matrix.setMaximumHeight(104)
        metrics_layout.addWidget(self.dis_matrix)
        self._tab(tabs, verified, "CSV ground truth")
        self.dis_categories = self._table(("Category", "Records", "Disputed", "Disputed (%)",
                                      "Model", "Errors", "Errors (%)"))
        self.dis_categories.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self._tab(tabs, self.dis_categories, "Attack categories")

        footer = QHBoxLayout()
        self.dis_export_kind = self._choices(EXPORTS)
        self.dis_export_kind.currentIndexChanged.connect(self._sync_disagreement_actions)
        self.dis_export = self._button("Export analytics CSV", self._export_disagreement)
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

    def _fill_filter(self, widget: QComboBox, name: str, values) -> None:
        widget.blockSignals(True)
        widget.clear()
        widget.addItem(self.locale.text(name), None)
        for key, label in values:
            widget.addItem(label, key)
        widget.blockSignals(False)

    def _reset_disagreement(self) -> None:
        self.dis_attempted = self.dis_has_categories = self.dis_has_metrics = False
        self.dis_summary_rows = []
        self.dis_category_rows = []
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
        self.dis_results.setColumnWidth(0, 85)
        self.dis_chart.bars([])
        self.dis_pairs.bars([])
        self.dis_matrix_key.clear()
        self.locale.bind(self.dis_status.setText, "Open result: {filename}", filename=self.result_entry.filename)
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
        self.dis_summary_rows = rows
        self._render_disagreement_tables()
        self.dis_chart.bars([(str(i), count) for i, count in enumerate(stats.vote_counts)])
        self.dis_pairs.bars([
            ("/".join(SHORT_NAMES[model] for model in name.split(" / ")), count)
            for group, name, count, _ in rows if group == "pair"
        ])
        self.locale.bind(
            self.dis_status.setText, "{filename} · {total:,} connections · {unanimous:,} unanimous · {disputed:,} disputed",
            filename=self.result_entry.filename, total=stats.total,
            unanimous=stats.unanimous, disputed=stats.disagreement,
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
        self.locale.bind(self.dis_page_label.setText, "Page {number:,} / {pages:,}",
                         number=self.dis_page + 1, pages=count)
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
        self.dis_category_rows = []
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
            self.dis_matrix_key.addItem(self._model_name(model), (model, tn, fp, fn, tp))
        self.dis_matrix_key.blockSignals(False)
        self._update_matrix()
        _populate(self.dis_metrics, [
            (self._model_name(row[0]), *row[1:5], *(round(value, 5) for value in row[5:]))
            for row in metrics
        ], sortable=False)
        for index, row in enumerate(metrics):
            self.dis_metrics.item(index, 0).setData(Qt.ItemDataRole.UserRole, row[0])
        self.dis_category_rows = breakdown
        self._render_disagreement_tables()
        categories = dict.fromkeys(row[0] for row in breakdown)
        self._fill_filter(self.dis_category, "All categories",
                          [(key, key or self.locale.text("(empty)")) for key in categories])
        if state == "missing":
            message = "No source label column. Agreement and available categories can still be explored."
        elif state == "invalid":
            message = "Source labels must all be 0 or 1. Ground-truth metrics are unavailable."
        elif evaluate:
            message = "Evaluated against verified source labels. Confusion matrix cells are TN, FP, FN, TP."
        else:
            message = "Verified source has valid labels. Enable evaluation and read it again to see metrics."
        self.locale.bind(self.dis_status.setText, message)

    def _update_matrix(self) -> None:
        values = self.dis_matrix_key.currentData()
        if values is None:
            self.dis_matrix.setRowCount(0)
            return
        _, tn, fp, fn, tp = values
        _populate(self.dis_matrix, [(tn, fp), (fn, tp)], sortable=False)
        self.dis_matrix.setVerticalHeaderLabels([self.locale.text(name) for name in
                                                 ("Actual normal", "Actual anomaly")])

    def _model_name(self, key: str) -> str:
        return self.locale.text("Ensemble") if key == "ensemble" else MODEL_NAMES.get(key, key)

    def _translate_dynamic_filters(self) -> None:
        for combo, label in (
            (self.vote_filter, "Any vote count"), (self.dis_category, "All categories"),
            (self.dis_votes, "Any vote count"), (self.dis_outlier, "Any dissenting model"),
        ):
            combo.setItemText(0, self.locale.text(label))
        empty = self.dis_category.findData("")
        if empty >= 0:
            self.dis_category.setItemText(empty, self.locale.text("(empty)"))
        for index in range(self.dis_matrix_key.count()):
            key = self.dis_matrix_key.itemData(index)[0]
            self.dis_matrix_key.setItemText(index, self._model_name(key))
        for row in range(self.dis_metrics.rowCount()):
            item = self.dis_metrics.item(row, 0)
            item.setText(self._model_name(item.data(Qt.ItemDataRole.UserRole)))
            item.setToolTip(item.text())
        self._update_matrix()

    def _agreement_name(self, key: str, names: dict[str, str]) -> str:
        if key in names:
            return self.locale.text(names[key])
        return " / ".join(self._model_name(model) for model in key.split(" / "))

    def _render_disagreement_tables(self) -> None:
        tr = self.locale.text
        groups = {"overall": "Overall", "votes": "Votes", "pair": "Model pair", "outlier": "Lone dissent"}
        names = {"total": "Total connections", "unanimous": "Agreement", "disagreement": "Disagreement"}
        _populate(self.dis_summary, [
            (tr(groups[group]), self._agreement_name(key, names), count, round(rate * 100, 2))
            for group, key, count, rate in self.dis_summary_rows
        ])
        _populate(self.dis_categories, [
            (category or tr("(empty)"), total, disputed, round(rate * 100, 2), self._model_name(model),
             errors, round(error_rate * 100, 2) if error_rate is not None else None)
            for category, total, disputed, rate, model, errors, error_rate in self.dis_category_rows
        ])

    def _export_disagreement(self) -> None:
        if self.worker is not None or self.result_index is None:
            return
        kind = self.dis_export_kind.currentData()
        chosen, _ = QFileDialog.getSaveFileName(
            self, self.locale.text("Export analytics"), f"{kind}.csv", "CSV (*.csv)",
            options=QFileDialog.Option.DontUseNativeDialog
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
        self.locale.bind(self.dis_status.setText, "Exported {count:,} rows to {path}.",
                         count=count, path=path)
