"""Load and inspect the official UNSW-NB15 train and test CSV files."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .csv import CsvSummary, load_csv, summarize_csv

DATASET_URL = "https://research.unsw.edu.au/projects/unsw-nb15-dataset"
TRAIN_FILENAME = "UNSW_NB15_training-set.csv"
TEST_FILENAME = "UNSW_NB15_testing-set.csv"
CATEGORICAL_FEATURES = ("proto", "service", "state")
REQUIRED_COLUMNS = ("label", "attack_cat", *CATEGORICAL_FEATURES)


@dataclass(frozen=True)
class DatasetStatistics:
    """Counts and observed pandas types for one source split."""

    summary: CsvSummary
    dtypes: pd.Series
    missing_by_column: pd.Series
    labels: pd.Series
    attack_categories: pd.Series


def validate_schema(data: pd.DataFrame) -> None:
    """Require unique columns and a complete binary target."""
    if not data.columns.is_unique:
        raise ValueError("UNSW-NB15 column names must be unique.")
    missing = set(REQUIRED_COLUMNS).difference(data.columns)
    if missing:
        raise ValueError(f"Missing required UNSW-NB15 columns: {', '.join(sorted(missing))}")
    if data.empty:
        raise ValueError("The UNSW-NB15 split contains no rows.")
    if not data["label"].isin([0, 1]).all():
        raise ValueError("UNSW-NB15 label must contain only 0 and 1, with no missing values.")


def class_distribution(data: pd.DataFrame) -> pd.Series:
    """Count rows per binary class in label order."""
    return data["label"].value_counts(dropna=False).sort_index()


def dataset_statistics(data: pd.DataFrame) -> DatasetStatistics:
    """Inspect a source split without filtering or altering any rows."""
    validate_schema(data)
    return DatasetStatistics(
        summary=summarize_csv(data),
        dtypes=data.dtypes.astype(str),
        missing_by_column=data.isna().sum(),
        labels=class_distribution(data),
        attack_categories=data["attack_cat"].value_counts(dropna=False),
    )


def load_unsw_nb15(raw_dir: str | Path = "data/raw") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the official train and test files in that order."""
    directory = Path(raw_dir)
    train_path = directory / TRAIN_FILENAME
    test_path = directory / TEST_FILENAME
    missing = [str(path) for path in (train_path, test_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing UNSW-NB15 files: {', '.join(missing)}. "
            f"Download the official train and test CSV files from {DATASET_URL} "
            f"and place them in {directory}."
        )

    with train_path.open("rb") as source:
        train = load_csv(source)
    with test_path.open("rb") as source:
        test = load_csv(source)
    validate_schema(train)
    validate_schema(test)
    return train, test
