import json
import sys

import pytest

from inadm.desktop.diagnostics import configure_logging, logger, record_error
from inadm.desktop.localization import Localizer, catalog
from inadm.desktop.paths import DesktopPaths, data_locations, frozen_locale_directory, preserve_legacy_history, qt_catalog_path
from inadm.inference.models import load_predictor
from inadm.storage.history import HistoryStore


def test_frozen_resources_and_configured_models_independent_of_cwd(tmp_path, monkeypatch):
    distribution = tmp_path / "Папка INADM"
    internal = distribution / "_internal"
    directory = internal / "inadm" / "desktop" / "locales"
    directory.mkdir(parents=True)
    (directory / "uk.json").write_text(json.dumps(catalog(), ensure_ascii=False), encoding="utf-8")
    (directory / "qtbase_uk.qm").touch()
    isolated = tmp_path / "cwd"
    isolated.mkdir()
    monkeypatch.chdir(isolated)
    with monkeypatch.context() as frozen:
        frozen.setattr(sys, "frozen", True, raising=False)
        frozen.setattr(sys, "_MEIPASS", str(internal), raising=False)
        frozen.setattr(sys, "executable", str(distribution / "INADM.exe"))
        app_paths = DesktopPaths.for_data(tmp_path / "local-data")
        assert app_paths.configured("models") == distribution / "models"
        assert app_paths.configured("relative-models") == distribution / "relative-models"
        assert app_paths.configured(str(tmp_path / "custom-models")) == tmp_path / "custom-models"
        assert app_paths.data == tmp_path / "local-data"
        assert frozen_locale_directory() == directory
        assert qt_catalog_path() == directory / "qtbase_uk.qm"
        catalog.cache_clear()
        try:
            assert catalog()["Dashboard"] == "Огляд"
        finally:
            catalog.cache_clear()


def test_windows_data_root_uses_local_appdata(tmp_path, monkeypatch):
    with monkeypatch.context() as windows:
        windows.setattr(sys, "platform", "win32")
        windows.setenv("LOCALAPPDATA", str(tmp_path))
        assert data_locations()[0] == tmp_path / "INADM"


def test_previous_history_is_imported_without_overwriting_or_touching_results(tmp_path):
    previous = tmp_path / "previous"
    data = tmp_path / "INADM"
    history = HistoryStore(previous / "history.sqlite3")
    predictions = previous / "output.csv"
    result = b"row,anomaly_score,prediction\n1,0.8,1\n"
    predictions.write_bytes(result)
    entry = history.record("traffic.csv", "isolation_forest", 1, 1, predictions)
    original_history = history.path.read_bytes()
    preserve_legacy_history(data, previous)
    new_history = HistoryStore(data / "history.sqlite3")
    assert new_history.entries() == [entry]
    assert predictions.read_bytes() == result
    assert history.path.read_bytes() == original_history
    later = new_history.record("another.csv", "random_forest", 2, 0, None)
    preserve_legacy_history(data, previous)
    assert new_history.entries() == [later, entry]


def test_missing_model_directory_and_missing_artifact_have_distinct_errors(tmp_path):
    missing_dir = tmp_path / "custom"
    with pytest.raises(FileNotFoundError, match="Model directory unavailable") as unavailable:
        load_predictor(missing_dir, "autoencoder")
    missing_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="Model artifact missing") as missing:
        load_predictor(missing_dir, "autoencoder")
    locale = Localizer("uk")
    assert locale.error(str(unavailable.value)).startswith("Каталог моделей недоступний")
    assert locale.error(str(missing.value)).endswith("autoencoder_config.json")


def test_error_log_is_local_and_does_not_include_traffic_values(tmp_path):
    configure_logging(tmp_path)
    try:
        try:
            raise ValueError("secret-traffic-value")
        except ValueError as error:
            record_error("CSV analysis", error)
        log = (tmp_path / "logs" / "inadm.log").read_text(encoding="utf-8")
        assert "CSV analysis: ValueError" in log
        assert "test_windows_packaging.py" in log
        assert "secret-traffic-value" not in log
    finally:
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()
