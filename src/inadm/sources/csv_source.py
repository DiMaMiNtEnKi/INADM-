"""Stream UTF-8 CSV records and fingerprint the bytes actually read."""

import csv
import hashlib
import io
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd


class DataSource(Protocol):
    """A source of feature frames with columns compatible with the detector."""

    def batches(self, batch_size: int) -> Iterator[pd.DataFrame]: ...


@dataclass(frozen=True)
class SourceReceipt:
    path: str
    sha256: str


class _HashingStream(io.RawIOBase):
    def __init__(self, source):
        self.source = source
        self.digest = hashlib.sha256()

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        count = self.source.readinto(buffer)
        self.digest.update(memoryview(buffer)[:count])
        return count


def _signature(stat: os.stat_result) -> tuple:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class CsvRecords:
    """Read raw logical records in the same order used for prediction."""

    def __init__(self, path: Path):
        self.path = path.resolve()
        self.receipt: SourceReceipt | None = None

    @contextmanager
    def open(self):
        self.receipt = None
        with self.path.open("rb", buffering=0) as source:
            initial = _signature(os.fstat(source.fileno()))
            hashing = _HashingStream(source)
            with io.TextIOWrapper(io.BufferedReader(hashing), encoding="utf-8-sig", newline="") as text:
                reader = csv.reader(text, strict=True)
                try:
                    header = next(reader, [])
                    if not header or any(not column.strip() for column in header):
                        raise ValueError("CSV must have a header with non-empty column names.")
                    if len(set(header)) != len(header):
                        raise ValueError("CSV column names must be unique.")

                    def rows():
                        for record in reader:
                            if not record or (len(record) == 1 and not record[0].strip() and len(header) > 1):
                                continue
                            if len(record) > len(header):
                                raise ValueError(f"CSV has more fields in a row than in its header (line {reader.line_num}).")
                            yield record + [""] * (len(header) - len(record))
                        if initial != _signature(os.fstat(source.fileno())) or initial != _signature(self.path.stat()):
                            raise ValueError("The source CSV changed while it was being read.")
                        self.receipt = SourceReceipt(str(self.path), hashing.digest.hexdigest())

                    yield header, rows()
                except (csv.Error, UnicodeError) as error:
                    raise ValueError(f"Invalid UTF-8 CSV near line {reader.line_num}: {error}") from error


# Use the standard CSV missing-value spellings accepted during offline training.
_MISSING = (
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan",
    "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None",
    "n/a", "nan", "null",
)


@dataclass
class CsvSource:
    path: Path
    receipt: SourceReceipt | None = None

    def batches(self, batch_size: int) -> Iterator[pd.DataFrame]:
        if batch_size < 1:
            raise ValueError("Batch size must be positive.")
        self.receipt = None
        records = CsvRecords(self.path)
        with records.open() as (header, rows):
            while batch := list(islice(rows, batch_size)):
                yield pd.DataFrame(batch, columns=header).replace(list(_MISSING), np.nan)
        self.receipt = records.receipt
