"""Write bounded, privacy-preserving desktop diagnostics."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from traceback import extract_tb

logger = logging.getLogger("inadm.desktop")
logger.setLevel(logging.INFO)
logger.propagate = False


def configure_logging(data: Path) -> None:
    directory = data / "logs"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "inadm.log"
    for handler in logger.handlers[:]:
        if isinstance(handler, RotatingFileHandler):
            if handler.baseFilename == str(path.resolve()):
                return
            logger.removeHandler(handler)
            handler.close()
    handler = RotatingFileHandler(path, maxBytes=512 * 1024, backupCount=2,
                                  encoding="utf-8", delay=False)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)


def record_error(operation: str, error: BaseException) -> None:
    """Record exception type, numeric OS codes and stack locations, without input values."""
    frames = " > ".join(
        f"{Path(frame.filename).name}:{frame.lineno}:{frame.name}"
        for frame in extract_tb(error.__traceback__)
    )
    logger.error("%s: %s errno=%s winerror=%s stack=%s", operation, type(error).__name__,
                 getattr(error, "errno", None), getattr(error, "winerror", None), frames)
