"""Desktop message catalog and in-place translation of Qt widgets."""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib.resources import files

from PySide6.QtCore import QCoreApplication, QTranslator

from inadm.desktop.paths import frozen_locale_directory, qt_catalog_path

LANGUAGES = {"uk": "Українська", "en": "English"}
DEFAULT_LANGUAGE = "uk"


def language_code(value: str) -> str:
    return value if value in LANGUAGES else DEFAULT_LANGUAGE


@cache
def catalog() -> dict[str, str]:
    frozen = frozen_locale_directory()
    resource = frozen / "uk.json" if frozen else files("inadm.desktop").joinpath("locales", "uk.json")
    return json.loads(resource.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Phrase:
    message: str


@dataclass(frozen=True)
class Diagnostic:
    detail: str


class Localizer:
    """Keep source messages and formatting arguments separate from displayed text."""

    def __init__(self, language: str):
        self.language = language_code(language)
        self.bindings: dict[Callable, tuple[str, dict]] = {}
        self._install_qt_catalog()

    def text(self, message: str, **values) -> str:
        template = catalog().get(message, message) if self.language == "uk" else message
        fields = {
            name: self.text(value.message) if isinstance(value, Phrase)
            else self.error(value.detail) if isinstance(value, Diagnostic) else value
            for name, value in values.items()
        }
        return template.format(**fields)

    def bind(self, setter: Callable, message: str, **values) -> None:
        self.bindings[setter] = message, values
        setter(self.text(message, **values))

    def change(self, language: str) -> None:
        self.language = language_code(language)
        self._install_qt_catalog()
        for setter, (message, values) in tuple(self.bindings.items()):
            setter(self.text(message, **values))

    def _install_qt_catalog(self) -> None:
        app = QCoreApplication.instance()
        if app is None:
            return
        translator = getattr(app, "_inadm_qt_translator", None)
        if translator is not None:
            app.removeTranslator(translator)
        app._inadm_qt_translator = None
        if self.language == "uk":
            translator = QTranslator()
            if translator.load(str(qt_catalog_path())):
                app.installTranslator(translator)
                app._inadm_qt_translator = translator

    def error(self, detail: str) -> str:
        """Render desktop diagnostics in the selected language."""
        if self.language == "en" or detail in catalog():
            return self.text(detail) if detail in catalog() else detail
        if detail.startswith("Cannot align original CSV with saved predictions: "):
            cause = detail.split(": ", 1)[1]
            return self.text("Cannot align original CSV with saved predictions: {error}", error=self.error(cause))
        if match := re.fullmatch(r"Incompatible feature columns\. Missing: (.*)\. Extra: (.*)\.", detail):
            return self.text("Incompatible feature columns. Missing: {missing}. Extra: {extra}.",
                             missing=match[1], extra=match[2])
        if detail.startswith("Model directory unavailable: "):
            return self.text("Model directory unavailable: {path}", path=detail.split(": ", 1)[1])
        if detail.startswith("Model artifact missing: "):
            return self.text("Model artifact missing: {path}", path=detail.split(": ", 1)[1])
        if match := re.match(r"Cannot load (Isolation Forest|Random Forest|Autoencoder) artifacts:", detail):
            return self.text("Cannot load {model} artifacts. Check the saved files.", model=match[1])
        if match := re.match(r'Invalid UTF-8 CSV near line (\d+):', detail):
            return self.text("Invalid UTF-8 CSV near line {number}.", number=match[1])
        if match := re.fullmatch(r"CSV has more fields in a row than in its header \(line (\d+)\)\.", detail):
            return self.text("CSV has more fields than its header at line {number}.", number=match[1])
        if detail.startswith(("[Errno 2]", "[WinError 2]", "[WinError 3]")):
            return self.text("The requested file or directory is unavailable.")
        if detail.startswith(("[Errno 13]", "[WinError 5]", "[WinError 32]")):
            return self.text("The requested file could not be accessed. Check permissions and close other programs using it.")
        if detail.startswith(("Unable to parse string", "could not convert string to float")):
            return self.text("The CSV contains an invalid numeric feature.")
        if detail.startswith(("Invalid prediction CSV", "Invalid prediction record", "Invalid anomaly score",
                              "Invalid voting metadata")):
            return self.text("The prediction CSV is invalid or damaged.")
        if detail == "database is locked":
            return self.text("The analysis history database is busy.")
        if detail in ("unable to open database file", "file is not a database",
                      "database disk image is malformed", "attempt to write a readonly database"):
            return self.text("Cannot open or write the analysis history database. Check the file and its permissions.")
        if detail == "database or disk is full":
            return self.text("The output disk is full.")
        if detail.startswith(("[Errno 28]", "[WinError 112]")):
            return self.text("The output disk is full.")
        return self.text("An unexpected error occurred.")
