"""Read traffic features from local CSV files in bounded batches."""

import csv
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd

from inadm.data.unsw_nb15 import CATEGORICAL_FEATURES


class DataSource(Protocol):
    """A source of feature frames with columns compatible with the detector."""

    def batches(self, batch_size: int) -> Iterator[pd.DataFrame]: ...


@dataclass(frozen=True)
class CsvSource:
    path: Path

    def batches(self, batch_size: int) -> Iterator[pd.DataFrame]:
        if batch_size < 1:
            raise ValueError("Batch size must be positive.")
        with self.path.open(encoding="utf-8-sig", newline="") as source:
            header = next(csv.reader(source, strict=True), [])
            if not header or any(not column.strip() for column in header):
                raise ValueError("CSV must have a header with non-empty column names.")
            if len(set(header)) != len(header):
                raise ValueError("CSV column names must be unique.")
            source.seek(0)
            with pd.read_csv(
                source, chunksize=batch_size, engine="python",
                dtype={column: "string" for column in CATEGORICAL_FEATURES if column in header},
            ) as reader:
                for frame in reader:
                    if not isinstance(frame.index, pd.RangeIndex):
                        raise ValueError("CSV has more fields in a row than in its header.")
                    if not frame.empty:
                        yield frame
