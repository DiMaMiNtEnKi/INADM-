import csv
import os
import time
from threading import Event

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent, QSettings, Qt
from PySide6.QtWidgets import QApplication, QFileDialog

from inadm.data.unsw_nb15 import TEST_FILENAME, TRAIN_FILENAME
from inadm.desktop.window import MainWindow
from inadm.desktop.worker import AnalysisWorker
from inadm.inference import AnalysisCancelled, analyze, export_results, load_predictor
from inadm.inference.models import MODEL_NAMES, Predictor
from inadm.models.autoencoder import TrainingConfig
from inadm.models.train_autoencoder import run_experiment as train_autoencoder
from inadm.models.train_isolation_forest import ExperimentConfig as IsolationConfig
from inadm.models.train_isolation_forest import run_experiment as train_isolation
from inadm.models.train_random_forest import ExperimentConfig as RandomConfig
from inadm.models.train_random_forest import run_experiment as train_random
from inadm.sources import CsvSource
from inadm.storage.history import HistoryStore


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    root = tmp_path_factory.mktemp("desktop-models")
    labels = np.arange(40) % 2
    traffic = pd.DataFrame({
        "id": np.arange(40),
        "proto": np.where(labels, "udp", "tcp"),
        "service": "http",
        "state": "FIN",
        "bytes": np.arange(40) + 100 * labels,
        "label": labels,
        "attack_cat": np.where(labels, "Generic", "Normal"),
    })
    traffic.to_csv(root / TRAIN_FILENAME, index=False)
    traffic.iloc[:12].to_csv(root / TEST_FILENAME, index=False)
    models = root / "models"
    reports = root / "reports"
    train_isolation(root, models, reports / "isolation_forest", IsolationConfig(n_estimators=5))
    train_random(root, models, reports / "random_forest", RandomConfig(n_estimators=5))
    train_autoencoder(
        root, models, reports / "autoencoder",
        TrainingConfig(hidden_dims=(5,), latent_dim=2, epochs=1, batch_size=4),
    )
    return models, reports, traffic.iloc[:12].copy()


@pytest.mark.parametrize("model_key", MODEL_NAMES)
def test_inference_uses_saved_artifacts_without_refitting(artifacts, monkeypatch, model_key):
    models, _, frame = artifacts

    def unexpected(*args, **kwargs):
        pytest.fail("Inference attempted to fit an estimator")

    for cls in (ColumnTransformer, IsolationForest, RandomForestClassifier):
        monkeypatch.setattr(cls, "fit", unexpected)
    monkeypatch.setattr(ColumnTransformer, "fit_transform", unexpected)
    predictor = load_predictor(models, model_key)
    ordinary = predictor.predict(frame)
    without_metadata = frame.drop(columns=["id", "label", "attack_cat"])
    changed = predictor.predict(without_metadata[without_metadata.columns[::-1]], batch_size=3)
    assert len(ordinary.scores) == len(frame)
    np.testing.assert_allclose(changed.scores, ordinary.scores, rtol=1e-6)
    np.testing.assert_array_equal(ordinary.labels, ordinary.scores >= predictor.threshold)
    np.testing.assert_array_equal(changed.labels, ordinary.labels)
    with pytest.raises(ValueError, match="Missing:.*bytes"):
        predictor.predict(frame.drop(columns="bytes"))
    with pytest.raises(ValueError, match="Extra:.*unknown"):
        predictor.predict(frame.assign(unknown=0))
    with pytest.raises(ValueError):
        predictor.predict(frame.assign(bytes="invalid"))


def test_missing_corrupt_and_incompatible_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="random_forest.joblib"):
        load_predictor(tmp_path, "random_forest")
    (tmp_path / "random_forest.joblib").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Cannot load Random Forest"):
        load_predictor(tmp_path, "random_forest")
    source = tmp_path / "bad.csv"
    source.write_text("bytes,bytes\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="column names must be unique"):
        list(CsvSource(source).batches(2))
    source.write_text("bytes,proto\n1,tcp,extra\n", encoding="utf-8")
    with pytest.raises(ValueError, match="more fields"):
        list(CsvSource(source).batches(2))


def test_streaming_export_and_sqlite_metadata(artifacts, tmp_path):
    models, _, frame = artifacts
    source = tmp_path / "traffic.csv"
    pd.concat([frame] * 100).to_csv(source, index=False)
    result_path = tmp_path / "result.csv"
    progress = []
    result = analyze(
        CsvSource(source), load_predictor(models, "random_forest"), result_path,
        batch_size=256, cancelled=lambda: False, progress=progress.append,
    )
    assert progress == [256, 512, 768, 1024, 1200]
    assert result.total == 1200
    assert len(result.preview) == 1000
    export = tmp_path / "export.csv"
    export_results(result_path, export)
    assert export.read_bytes() == result_path.read_bytes()
    with export.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert rows[-1]["row"] == "1200"
    assert sum(int(row["prediction"]) for row in rows) == result.anomalies

    database = tmp_path / "history.sqlite3"
    store = HistoryStore(database)
    entry = store.record(source.name, "random_forest", result.total, result.anomalies, result.path)
    transient = store.record(source.name, "autoencoder", 12, 1, None)
    assert HistoryStore(database).entries() == [transient, entry]
    assert entry.result_path == str(result_path)
    assert transient.result_path is None


def test_cancelled_analysis_preserves_existing_destination(artifacts, tmp_path):
    models, _, frame = artifacts
    source = tmp_path / "traffic.csv"
    frame.to_csv(source, index=False)
    destination = tmp_path / "result.csv"
    destination.write_text("existing", encoding="utf-8")
    progress = []
    with pytest.raises(AnalysisCancelled):
        analyze(
            CsvSource(source), load_predictor(models, "isolation_forest"), destination,
            batch_size=4, cancelled=lambda: bool(progress), progress=progress.append,
        )
    assert progress == [4]
    assert destination.read_text(encoding="utf-8") == "existing"
    assert set(tmp_path.iterdir()) == {source, destination}


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def wait_until(app, condition):
    deadline = time.monotonic() + 10
    while not condition() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    assert condition()


def close_window(window):
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_window_runs_worker_sorts_exports_and_reopens_history(app, artifacts, tmp_path, monkeypatch):
    monkeypatch.setattr("inadm.desktop.window.PAGE_SIZE", 5)
    models, reports, frame = artifacts
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    settings.setValue("language", "en")
    window = MainWindow(tmp_path / "state", settings)
    window.show()
    try:
        assert window.pages.count() == 6
        assert "No analyses" in window.dashboard.text()
        window.models_dir.setText(str(models))
        window.reports_dir.setText(str(reports))
        window.batch_size.setValue(3)
        window.save_settings()
        window.navigation.setCurrentRow(2)
        assert "Test metrics:" in window.inventory.toPlainText()
        window.navigation.setCurrentRow(1)
        source = tmp_path / "traffic.csv"
        frame.to_csv(source, index=False)
        window.input_path.setText(str(source))
        window.start_analysis()
        first_worker = window.worker
        assert first_worker is not None and not window.run_button.isEnabled()
        window.start_analysis()
        assert window.worker is first_worker
        wait_until(app, lambda: window.worker is None)
        assert "12 rows" in window.status.text(), window.status.text()
        assert window.run_button.isEnabled() and not window.cancel_button.isEnabled()
        index = window.result_index
        assert index.path.is_file()
        assert index.stats.total == 12
        assert set(index.stats.by_model) == set(MODEL_NAMES)
        assert window.results.rowCount() == 5
        assert window.page_label.text() == "Page 1 / 3"

        def visible_record_numbers():
            return [
                window.results.item(row, 0).data(Qt.ItemDataRole.DisplayRole)
                for row in range(window.results.rowCount())
            ]

        all_rows = visible_record_numbers()
        for _ in range(2):
            window.next_page.click()
            all_rows.extend(visible_record_numbers())
        assert all_rows == list(range(1, 13))
        assert not window.next_page.isEnabled()

        window._sort_results(0)
        assert visible_record_numbers() == [12, 11, 10, 9, 8]
        with window.result_path.open(encoding="utf-8", newline="") as handle:
            saved_rows = list(csv.DictReader(handle))
        anomaly_rows = [
            int(row["row"]) for row in reversed(saved_rows) if row["ensemble_prediction"] == "1"
        ]
        assert len(anomaly_rows) == index.stats.anomalies
        assert 0 < len(anomaly_rows) < 12
        window.decision_filter.setCurrentIndex(window.decision_filter.findData(1))
        assert visible_record_numbers() == anomaly_rows[:5]
        window.decision_filter.setCurrentIndex(0)

        export = tmp_path / "export.csv"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(export), ""))
        window.export()
        wait_until(app, lambda: window.worker is None)
        assert export.read_bytes() == window.result_path.read_bytes()
        window.navigation.setCurrentRow(3)
        assert window.history_table.rowCount() == 1
        window.open_history(0)
        wait_until(app, lambda: window.worker is None)
        assert window.navigation.currentRow() == 1
        assert window.export_button.isEnabled()
        window.navigation.setCurrentRow(2)
        assert "Artifacts loaded successfully" in window.inventory.toPlainText()

        window.default_checks["isolation_forest"].setChecked(False)
        window.default_strategy.setCurrentIndex(window.default_strategy.findData("or"))
        window.save_settings()
        close_window(window)
        window = MainWindow(tmp_path / "state", settings)
        window.show()
        assert not window.model_checks["isolation_forest"].isChecked()
        assert window.model_checks["random_forest"].isChecked()
        assert window.strategy.currentData() == "or"
        assert window.batch_size.value() == 3
        window.open_history(0)
        wait_until(app, lambda: window.worker is None)
        assert window.result_entry.strategy == "majority"
        assert window.result_index.stats.total == 12
        assert visible_record_numbers() == [1, 2, 3, 4, 5]
        window.row_search.setText("2")
        assert window.results.rowCount() == 1
        window.export_filter.setCurrentIndex(window.export_filter.findData("anomaly"))
        window.include_features.setChecked(True)
        window.export()
        wait_until(app, lambda: window.worker is None)
        with export.open(encoding="utf-8", newline="") as file:
            predictions = list(csv.DictReader(file))
        assert predictions
        assert all(row["ensemble_prediction"] == "1" for row in predictions)
        for row in predictions:
            assert int(row["metadata__id"]) == int(row["row"]) - 1
            assert row["feature__proto"] == frame.iloc[int(row["row"]) - 1]["proto"]

        def unexpected(*args, **kwargs):
            pytest.fail("Opening or evaluating saved predictions must not load or run a model")

        monkeypatch.setattr("inadm.desktop.worker.load_predictor", unexpected)
        monkeypatch.setattr(Predictor, "predict", unexpected)
        window.open_history(0, disagreement=True)
        wait_until(app, lambda: window.worker is None)
        assert window.navigation.currentRow() == 5
        assert window.dis_summary.rowCount() == 13
        assert window.dis_metrics.rowCount() == 0
        window.dis_evaluate.setChecked(True)
        window.dis_source.click()
        wait_until(app, lambda: window.worker is None)
        assert window.dis_metrics.rowCount() == 4
        assert window.dis_matrix.rowCount() == 2
        assert window.dis_categories.rowCount() == 8
        window.dis_category.setCurrentIndex(window.dis_category.findData("Generic"))
        window.dis_only.setChecked(False)
        assert window.dis_results.rowCount() == 5
        assert window.dis_page_label.text() == "Page 1 / 2"
        analytics = tmp_path / "metrics.csv"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(analytics), ""))
        window.dis_export_kind.setCurrentIndex(window.dis_export_kind.findData("metrics"))
        window.dis_export.click()
        wait_until(app, lambda: window.worker is None)
        with analytics.open(encoding="utf-8", newline="") as file:
            model_metrics = list(csv.DictReader(file))
        assert {row["model"] for row in model_metrics} == {*MODEL_NAMES, "ensemble"}

        predictions_before = window.result_path.read_bytes()
        analytics_before = analytics.read_bytes()
        history_before = window.history.entries()
        open_index = window.result_index
        window.export_filter.setCurrentIndex(window.export_filter.findData("anomaly"))
        window.navigation.setCurrentRow(4)
        window.interface_language.setCurrentIndex(window.interface_language.findData("uk"))
        assert window.result_index is open_index and window.worker is None
        assert window.result_entry.strategy == "majority"
        assert window.strategy.currentData() == "or"
        assert window.dis_category.currentData() == "Generic"
        assert window.dis_export_kind.currentData() == "metrics"
        assert window.export_filter.currentData() == "anomaly"
        assert window.model_checks["random_forest"].isChecked()
        assert window.dis_page_label.text() == "Сторінка 1 / 2"
        assert window.results.horizontalHeaderItem(0).text() == "Рядок CSV"
        assert window.dis_results.horizontalHeaderItem(0).text() == "Рядок CSV"
        assert "Шкали різних моделей" in window.results.horizontalHeaderItem(1).toolTip()
        assert window.history_table.item(0, 4).text() == "Більшість"
        assert window.dis_chart.title == "Голоси за аномалію"
        assert window.dis_metrics.rowCount() == 4
        assert window.result_path.read_bytes() == predictions_before
        assert window.history.entries() == history_before

        window.navigation.setCurrentRow(5)
        window.dis_export.click()
        wait_until(app, lambda: window.worker is None)
        assert analytics.read_bytes() == analytics_before
        assert window.dis_status.text().startswith("Експортовано рядків: 4")
        window.interface_language.setCurrentIndex(window.interface_language.findData("en"))
        assert window.dis_status.text().startswith("Exported 4 rows")
        assert window.result_index is open_index
    finally:
        if window.worker is not None:
            window.cancel_analysis()
            wait_until(app, lambda: window.worker is None)
        close_window(window)


def test_worker_threads_emit_error_and_honor_interruption(app, artifacts, tmp_path, monkeypatch):
    models, _, frame = artifacts
    source = tmp_path / "traffic.csv"
    frame.to_csv(source, index=False)
    store = HistoryStore(tmp_path / "history.sqlite3")
    destination = tmp_path / "predictions.csv"

    failed = []
    missing = AnalysisWorker(source, tmp_path, "isolation_forest", destination, 3, store, True)
    missing.failed.connect(failed.append)
    missing.start()
    wait_until(app, lambda: not missing.isRunning())
    assert failed and "Model artifact missing" in failed[0]

    entered = Event()
    resume = Event()
    predict = Predictor.predict

    def gated(self, *args, **kwargs):
        entered.set()
        assert resume.wait(10)
        return predict(self, *args, **kwargs)

    monkeypatch.setattr(Predictor, "predict", gated)
    cancelled = []
    worker = AnalysisWorker(source, models, "isolation_forest", destination, 3, store, True)
    worker.cancelled.connect(lambda: cancelled.append(True))
    worker.start()
    try:
        wait_until(app, entered.is_set)
        worker.requestInterruption()
    finally:
        resume.set()
        wait_until(app, lambda: not worker.isRunning())
    assert cancelled == [True]
    assert not destination.exists()
    assert store.entries() == []
