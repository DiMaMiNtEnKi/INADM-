"""Launch the desktop application and handle failures in windowed builds."""

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from inadm.desktop.diagnostics import configure_logging, record_error


def _native_error(title: str, message: str) -> None:
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, message, title, 0x10)
    elif sys.stderr:
        print(f"{title}: {message}", file=sys.stderr)


def _smoke_check(app, window, settings) -> dict:
    from PySide6.QtCore import QCoreApplication

    from inadm.inference.export import export_filtered

    platform = app.platformName()
    if getattr(sys, "frozen", False) and sys.platform == "win32" and platform != "windows":
        raise RuntimeError("The native Windows Qt platform plugin did not initialize.")
    if not window.isVisible() or window.pages.count() != 6:
        raise RuntimeError("Desktop window did not initialize.")
    if window.navigation.item(0).text() != "Огляд":
        raise RuntimeError("Ukrainian startup text is unavailable.")
    if QCoreApplication.translate("QPlatformTheme", "Cancel") != "Скасувати":
        raise RuntimeError("Qt Ukrainian translations are unavailable.")
    # An isolated legacy-format fixture checks the export contract without loading models.
    predictions = window.data_dir / "smoke-predictions.csv"
    predictions.write_bytes(b"row,anomaly_score,prediction\n1,0.8,1\n")
    export = window.data_dir / "smoke-export.csv"
    export_filtered(predictions, export)
    expected = export.read_bytes()
    for code, caption in (("en", "Dashboard"), ("uk", "Огляд")):
        window.interface_language.setCurrentIndex(window.interface_language.findData(code))
        if window.navigation.item(0).text() != caption or settings.value("language") != code:
            raise RuntimeError("Language switching or persistence failed.")
        export_filtered(predictions, export)
        if export.read_bytes() != expected:
            raise RuntimeError("CSV export changed after switching the interface language.")
    return {"status": "ok", "platform": platform, "pages": 6, "languages": ["uk", "en"],
            "csv_unchanged": True}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", metavar="RECEIPT", type=Path)
    smoke = parser.parse_args(argv).smoke_test
    session = None
    app = None
    hook = sys.excepthook
    # A failure importing Qt still needs a logfile and a visible Windows error.
    local = os.environ.get("LOCALAPPDATA") if sys.platform == "win32" else None
    try:
        if smoke:
            session = TemporaryDirectory(prefix="inadm-smoke-", dir=smoke.resolve().parent)
            configure_logging(Path(session.name))
        elif local:
            configure_logging(Path(local) / "INADM")

        from PySide6.QtCore import QCoreApplication, QEvent, QSettings, QTimer
        from PySide6.QtWidgets import QApplication, QMessageBox

        from inadm.desktop.paths import data_locations, preserve_legacy_history

        if getattr(sys, "frozen", False) and sys.platform == "win32":
            if not any((Path(folder) / "platforms" / "qwindows.dll").is_file()
                       for folder in QCoreApplication.libraryPaths()):
                raise ImportError("Missing Windows Qt platform plugin: qwindows.dll")
        app = QApplication(["INADM"])
        app.setOrganizationName("INADM")
        app.setApplicationName("INADM")
        data, previous = data_locations()
        if session is not None:
            data = Path(session.name)
            settings = QSettings(str(data / "settings.ini"), QSettings.Format.IniFormat)
        else:
            settings = QSettings()
            configure_logging(data)
            preserve_legacy_history(data, previous)

        from inadm.desktop.localization import Localizer
        from inadm.desktop.window import MainWindow

        window = MainWindow(data, settings)

        def show_error(_kind, error, _traceback):
            record_error("desktop callback", error)
            QMessageBox.critical(
                window, window.locale.text("Unable to complete the operation"), window.locale.error(str(error))
            )

        if not smoke:
            sys.excepthook = show_error

        result = {}

        def verify():
            try:
                result.update(_smoke_check(app, window, settings))
            except Exception as error:
                record_error("smoke verification", error)
                result.update(status="failed", error=str(error))
            finally:
                window.close()

        window.show()
        if smoke:
            QTimer.singleShot(100, verify)
        status = app.exec()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        if smoke:
            smoke.write_text(json.dumps(result or {"status": "failed"}, ensure_ascii=False) + "\n",
                             encoding="utf-8")
            return status or int(result.get("status") != "ok")
        return status
    except Exception as error:
        record_error("startup", error)
        if smoke:
            smoke.write_text(json.dumps({"status": "failed", "error": str(error)}) + "\n", encoding="utf-8")
        else:
            dependency = isinstance(error, ImportError) or getattr(error, "winerror", None) in (126, 127, 193, 1114)
            default = (
                "Не вдалося завантажити бібліотеку або DLL. Перевірте повноту папки INADM.\n"
                "A required library or DLL could not be loaded. Check the INADM folder."
                if dependency else
                "Не вдалося запустити INADM. Перевірте доступ до каталогу даних.\n"
                "INADM could not start. Check access to the application data folder."
            )
            if app is not None:
                try:
                    locale = Localizer(settings.value("language", "uk", type=str))
                    title = locale.text("Unable to start INADM")
                    if dependency:
                        message = locale.text("A required library or DLL could not be loaded. Check the INADM folder.")
                    elif isinstance(error, sqlite3.Error):
                        message = locale.text("Cannot open the analysis history database.")
                    else:
                        message = locale.error(str(error))
                    QMessageBox.critical(None, title, message)
                except Exception:
                    _native_error("INADM", default)
            else:
                _native_error("INADM", default)
        return 1
    finally:
        sys.excepthook = hook
        if session is not None:
            # Release the rotating log before deleting the isolated Windows smoke directory.
            from inadm.desktop.diagnostics import logger

            for handler in logger.handlers[:]:
                logger.removeHandler(handler)
                handler.close()
            session.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
