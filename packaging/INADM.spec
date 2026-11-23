# -*- mode: python ; coding: utf-8 -*-
"""Windows x64 onedir specification for the INADM desktop application."""

import struct
import sys
from pathlib import Path

if sys.platform != "win32" or sys.version_info[:2] != (3, 12) or struct.calcsize("P") != 8:
    raise SystemExit("Use this specification with Python 3.12 x64 on Windows.")

import PySide6
from PySide6.QtCore import QLibraryInfo
from PyInstaller.utils.hooks import collect_data_files

root = Path(SPECPATH).resolve().parent
qt_package = Path(PySide6.__file__).resolve().parent
qt_translations = Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath))
qt_plugins = Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath))
qt_catalog = qt_translations / "qtbase_uk.qm"
qt_platform = qt_plugins / "platforms" / "qwindows.dll"
if not (qt_catalog.is_file() and qt_platform.is_file()):
    raise SystemExit("The PySide6 installation is missing qtbase_uk.qm or qwindows.dll.")

datas = collect_data_files("inadm.desktop", includes=["locales/uk.json"])
if not datas:
    raise SystemExit("The Ukrainian INADM message catalog was not collected.")
datas.append((str(qt_catalog), "inadm/desktop/locales"))
binaries = [(str(qt_platform), str(Path("PySide6") / qt_platform.parent.relative_to(qt_package)))]

# These modules are resolved by name in existing Joblib artifacts. PyInstaller's
# standard PySide6, sklearn, SciPy, NumPy, pandas and torch hooks handle their
# native dependencies, including the DLLs in the installed CPU torch wheel.
hidden = [
    "shiboken6", "joblib.numpy_pickle", "sklearn.compose._column_transformer",
    "sklearn.ensemble._forest", "sklearn.ensemble._iforest", "sklearn.impute._base",
    "sklearn.pipeline", "sklearn.preprocessing._data", "sklearn.preprocessing._encoders",
    "sklearn.preprocessing._function_transformer", "sklearn.tree._classes",
    "scipy.sparse._csr", "torch.serialization",
]

a = Analysis(
    [str(root / "packaging" / "desktop_entry.py")],
    pathex=[str(root / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden,
    excludes=["streamlit", "plotly", "pytest", "tkinter", "matplotlib", "IPython",
              "torchvision", "torchaudio", "transformers"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="INADM",
          console=False, upx=False, contents_directory="_internal")
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="INADM")
