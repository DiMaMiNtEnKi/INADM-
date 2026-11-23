"""Resolve packaged assets separately from writable desktop state."""

import os
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from PySide6.QtCore import QLibraryInfo, QStandardPaths


@dataclass(frozen=True)
class DesktopPaths:
    data: Path
    resources: Path

    @classmethod
    def for_data(cls, data: Path):
        if getattr(sys, "frozen", False):
            return cls(data, Path(sys.executable).resolve().parent)
        location = Path(__file__).resolve()
        root = location.parents[3] if len(location.parents) > 3 else data
        if (root / "pyproject.toml").is_file() and location == root / "src/inadm/desktop/paths.py":
            return cls(data, root)
        return cls(data, data)

    def configured(self, value: str) -> Path:
        return (self.resources / Path(value).expanduser()).resolve()


def data_locations() -> tuple[Path, Path]:
    """Return the writable directory and the location used by older Qt builds."""
    previous = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation))
    local = os.environ.get("LOCALAPPDATA")
    data = Path(local) / "INADM" if sys.platform == "win32" and local else previous
    return data, previous


def frozen_locale_directory() -> Path | None:
    root = getattr(sys, "_MEIPASS", None) if getattr(sys, "frozen", False) else None
    return Path(root) / "inadm" / "desktop" / "locales" if root else None


def qt_catalog_path() -> Path:
    directory = frozen_locale_directory() or Path(
        QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    )
    return directory / "qtbase_uk.qm"


def preserve_legacy_history(data: Path, previous: Path) -> None:
    """Import an old history once, including committed transactions in its journal."""
    source, destination = previous / "history.sqlite3", data / "history.sqlite3"
    if source == destination or destination.exists() or not source.is_file():
        return
    data.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=data, suffix=".sqlite3", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as old:
            with closing(sqlite3.connect(temporary)) as new:
                old.backup(new)
        # Publish a complete copy without replacing a history created concurrently.
        try:
            if sys.platform == "win32":
                temporary.rename(destination)
            else:
                destination.hardlink_to(temporary)
        except FileExistsError:
            pass
    finally:
        temporary.unlink(missing_ok=True)
