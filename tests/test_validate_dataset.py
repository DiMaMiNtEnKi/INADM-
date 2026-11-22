import subprocess
import sys

import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from inadm.data.unsw_nb15 import DATASET_URL, TEST_FILENAME, TRAIN_FILENAME
from inadm.data.validate_dataset import count_shared_feature_rows, csr_storage_bytes, main


@pytest.fixture
def splits():
    columns = ["id", "proto", "service", "state", "bytes", "label", "attack_cat"]
    repeated = (1, "tcp", None, "FIN", 10, 0, "Normal")
    train = pd.DataFrame(
        [repeated, repeated, (2, "udp", None, "INT", 20, 1, "Generic")],
        columns=columns,
    )
    test = pd.DataFrame(
        [
            (3, "tcp", None, "FIN", 10, 1, "Generic"),
            (4, "tcp", None, "FIN", 10, 0, "Normal"),
            (5, "icmp", "dns", "FIN", 10, 0, "Normal"),
        ],
        columns=columns,
    )
    return train, test[test.columns[::-1]]


def test_count_overlap_ignores_metadata_and_preserves_inputs(splits):
    train, test = splits
    original_train = train.copy(deep=True)
    original_test = test.copy(deep=True)

    assert count_shared_feature_rows(train, test) == 1

    pd.testing.assert_frame_equal(train, original_train)
    pd.testing.assert_frame_equal(test, original_test)


def test_csr_storage_counts_all_three_buffers():
    matrix = csr_matrix([[0.0, 1.0], [2.0, 0.0]], dtype="float64")
    assert csr_storage_bytes(matrix) == 2 * 8 + 2 * 4 + 3 * 4


def test_report_checks_statistics_and_prepares_both_splits(tmp_path, capsys, splits):
    train, test = splits
    train_path = tmp_path / TRAIN_FILENAME
    test_path = tmp_path / TEST_FILENAME
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    originals = (train_path.read_bytes(), test_path.read_bytes())

    assert main(tmp_path) == 0

    report = capsys.readouterr()
    assert not report.err
    assert "Train: rows=3, columns=7, missing=3, duplicate rows=1" in report.out
    assert "Test: rows=3, columns=7, missing=2, duplicate rows=0" in report.out
    assert "normal (0)=2, anomaly (1)=1" in report.out
    assert "dtypes:" in report.out
    assert "Distinct feature rows shared by train and test: 1" in report.out
    assert "Prepared feature count: 6" in report.out
    assert "Train matrix: (3, 6), CSR storage" in report.out
    assert "Test matrix: (3, 6), CSR storage" in report.out
    assert "Total CSR matrix storage:" in report.out
    assert (train_path.read_bytes(), test_path.read_bytes()) == originals


def test_module_reports_missing_official_files(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "inadm.data.validate_dataset"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert TRAIN_FILENAME in result.stderr
    assert TEST_FILENAME in result.stderr
    assert DATASET_URL in result.stderr
    assert "Traceback" not in result.stderr
    assert not result.stdout


def test_report_rejects_invalid_label(tmp_path, capsys, splits):
    train, test = splits
    train.loc[0, "label"] = 42
    train.to_csv(tmp_path / TRAIN_FILENAME, index=False)
    test.to_csv(tmp_path / TEST_FILENAME, index=False)

    assert main(tmp_path) == 1
    assert "label must contain only 0 and 1" in capsys.readouterr().err
