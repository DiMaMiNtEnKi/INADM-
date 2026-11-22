"""Inspect and validate the official UNSW-NB15 train and test splits."""

import sys
from pathlib import Path

import pandas as pd
from scipy.sparse import csr_matrix

from inadm.data.unsw_nb15 import dataset_statistics, load_unsw_nb15
from inadm.features.preprocessing import prepare_unsw_nb15, split_features_target


def count_shared_feature_rows(train: pd.DataFrame, test: pd.DataFrame) -> int:
    """Count distinct raw feature tuples present in both splits.

    Missing cells match other missing cells in the same column. Duplicate
    tuples within a split count once and the input splits are left intact.
    """
    train_features, _ = split_features_target(train)
    test_features, _ = split_features_target(test)
    if set(train_features.columns) != set(test_features.columns):
        raise ValueError("Train and test must have the same feature columns to check overlap.")

    # CSV inference can assign different types to the same column, for
    # example when one file contains only missing values for a category.
    for column in train_features.columns:
        if train_features[column].dtype != test_features[column].dtype:
            train_features[column] = train_features[column].astype(object)
            test_features[column] = test_features[column].astype(object)

    shared = train_features.drop_duplicates().merge(
        test_features.drop_duplicates(),
        on=train_features.columns.tolist(),
        how="inner",
        validate="one_to_one",
    )
    return len(shared)


def csr_storage_bytes(matrix: csr_matrix) -> int:
    """Estimate retained CSR storage from its three underlying arrays."""
    return matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes


def _print_statistics(name: str, data: pd.DataFrame) -> None:
    stats = dataset_statistics(data)
    summary = stats.summary
    print(
        f"{name}: rows={summary.rows}, columns={summary.columns}, "
        f"missing={summary.missing_values}, duplicate rows={summary.duplicate_rows}"
    )
    print(f"  dtypes: {stats.dtypes.to_dict()}")
    print(f"  missing by column: {stats.missing_by_column.to_dict()}")
    print(
        f"  labels: normal (0)={stats.labels.get(0, 0)}, "
        f"anomaly (1)={stats.labels.get(1, 0)}"
    )


def main(raw_dir: str | Path = "data/raw") -> int:
    """Print the dataset report and return a shell exit code."""
    try:
        train, test = load_unsw_nb15(raw_dir)
        _print_statistics("Train", train)
        _print_statistics("Test", test)
        print(f"Distinct feature rows shared by train and test: {count_shared_feature_rows(train, test)}")
        prepared = prepare_unsw_nb15(train, test)
    except (OSError, ValueError) as error:
        print(f"UNSW-NB15 validation failed: {error}", file=sys.stderr)
        return 1

    print(f"Prepared feature count: {len(prepared.feature_names)}")
    total_bytes = 0
    for name, split in (("Train", prepared.train), ("Test", prepared.test)):
        storage = csr_storage_bytes(split.features)
        total_bytes += storage
        print(f"{name} matrix: {split.features.shape}, CSR storage ~{storage / 1024**2:.2f} MiB")
    print(f"Total CSR matrix storage: ~{total_bytes / 1024**2:.2f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
