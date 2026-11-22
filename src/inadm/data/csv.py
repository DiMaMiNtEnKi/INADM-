"""Read CSV files and compute dataset quality indicators."""

from dataclasses import dataclass
from typing import BinaryIO, TextIO

import pandas as pd
from pandas.errors import ParserError


@dataclass(frozen=True)
class CsvSummary:
    """Dimensions and quality indicators for a parsed CSV table."""

    rows: int
    columns: int
    missing_values: int
    duplicate_rows: int


def load_csv(source: BinaryIO | TextIO) -> pd.DataFrame:
    """Read a comma-separated CSV stream with a header."""
    data = pd.read_csv(source)
    # Pandas can infer an index when a record has more fields than the header.
    if not isinstance(data.index, pd.RangeIndex):
        raise ParserError("CSV has more fields in a data row than in the header.")
    return data


def summarize_csv(data: pd.DataFrame) -> CsvSummary:
    """Count missing cells and repeated rows after their first occurrence."""
    rows, columns = data.shape
    return CsvSummary(
        rows=rows,
        columns=columns,
        missing_values=int(data.isna().sum().sum()),
        duplicate_rows=int(data.duplicated().sum()),
    )
