"""Launch the desktop application."""

import sqlite3
import sys
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QEvent, QSettings, QStandardPaths
from PySide6.QtWidgets import QApplication, QMessageBox

from inadm.desktop.localization import Localizer
from inadm.desktop.window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setOrganizationName("INADM")
    app.setApplicationName("INADM")
    data_dir = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation))
    settings = QSettings()
    try:
        window = MainWindow(data_dir, settings)
    except (OSError, sqlite3.Error) as error:
        locale = Localizer(settings.value("language", "uk", type=str))
        QMessageBox.critical(None, locale.text("Unable to start INADM"), locale.error(str(error)))
        return 1
    window.show()
    status = app.exec()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
