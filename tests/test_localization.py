import json
import os
import subprocess
import sys
from string import Formatter

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent, QSettings
from PySide6.QtWidgets import QApplication

from inadm.desktop.localization import catalog
from inadm.desktop.window import MainWindow


def _close(window):
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_catalog_preserves_format_fields():
    formatter = Formatter()

    def fields(message):
        return sorted((name, spec, conversion) for _, name, spec, conversion in formatter.parse(message)
                      if name is not None)

    messages = catalog()
    assert len(messages) > 100
    assert messages["Dashboard"] == "Огляд"
    for original, translated in messages.items():
        assert fields(original) == fields(translated), original


def test_default_ukrainian_live_switch_and_settings(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.chdir(tmp_path)
    settings = QSettings(str(tmp_path / "config.ini"), QSettings.Format.IniFormat)
    settings.setValue("batch_size", 128)
    settings.setValue("default_models", "random_forest")
    state = tmp_path / "state"
    window = MainWindow(state, settings)
    try:
        assert window.locale.language == "uk"
        assert window.interface_language.currentData() == "uk"
        assert [window.navigation.item(i).text() for i in range(6)] == [
            "Огляд", "Аналіз CSV", "Моделі", "Історія", "Налаштування", "Розбіжності моделей"
        ]
        assert window.dashboard.text() == "Завершених аналізів ще немає."
        assert window.results.columnCount() == 0
        assert window.history_table.horizontalHeaderItem(1).text() == "Дата й час"
        assert window.dis_chart.title == "Голоси за аномалію"
        assert window.run_button.text() == "Аналізувати"
        assert window.input_path.placeholderText() == "Шлях до локального CSV"
        assert window.strategy.currentData() == "majority"
        assert window.strategy.currentText() == "Більшість"
        assert window.export_filter.currentData() == "all"
        assert window.export_filter.currentText() == "Усі результати"
        assert QCoreApplication.translate("QPlatformTheme", "Cancel") == "Скасувати"
        window.navigation.setCurrentRow(1)
        window._operation_progress(123)
        window._operation_failed("Original traffic CSV changed since analysis.")
        assert window.status.text().endswith("Вихідний CSV змінився після аналізу.")

        window.navigation.setCurrentRow(4)
        window.interface_language.setCurrentIndex(window.interface_language.findData("en"))
        assert window.navigation.currentRow() == 4
        assert [window.navigation.item(i).text() for i in range(6)] == [
            "Dashboard", "CSV Analysis", "Models", "History", "Settings", "Model Disagreement Analysis"
        ]
        assert window.history_table.horizontalHeaderItem(1).text() == "Date and time"
        assert window.dis_chart.title == "Votes for anomaly"
        assert window.run_button.text() == "Analyze"
        assert window.status.text().endswith("Original traffic CSV changed since analysis.")
        assert QCoreApplication.translate("QPlatformTheme", "Cancel") == "Cancel"
        assert settings.value("language") == "en"
    finally:
        _close(window)

    settings = QSettings(str(tmp_path / "config.ini"), QSettings.Format.IniFormat)
    window = MainWindow(state, settings)
    try:
        assert window.locale.language == "en"
        assert window.run_button.text() == "Analyze"
        assert window.batch_size.value() == 128
        assert window.default_checks["random_forest"].isChecked()
        assert not window.default_checks["autoencoder"].isChecked()
        window.interface_language.setCurrentIndex(window.interface_language.findData("uk"))
        assert window.run_button.text() == "Аналізувати"
        assert settings.value("language") == "uk"
        assert app is QApplication.instance()
    finally:
        _close(window)


def test_offscreen_desktop_unicode_outside_checkout(tmp_path):
    receipt = tmp_path / "smoke.json"
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    result = subprocess.run(
        [sys.executable, "-m", "inadm.desktop", "--smoke-test", str(receipt)],
        cwd=tmp_path, env=env, capture_output=True, timeout=30,
    )
    assert result.returncode == 0, (receipt.read_text(encoding="utf-8") if receipt.exists()
                                    else result.stderr.decode("utf-8", errors="replace"))
    assert json.loads(receipt.read_text(encoding="utf-8")) == {
        "status": "ok", "platform": "offscreen", "pages": 6, "languages": ["uk", "en"],
        "csv_unchanged": True,
    }
