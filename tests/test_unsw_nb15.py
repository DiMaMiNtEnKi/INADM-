import numpy as np
import pandas as pd
import pytest
from scipy.sparse import isspmatrix_csr

from inadm.data.unsw_nb15 import (
    DATASET_URL,
    TEST_FILENAME,
    TRAIN_FILENAME,
    dataset_statistics,
    load_unsw_nb15,
    validate_schema,
)
from inadm.features.preprocessing import (
    PreparedSplit,
    prepare_unsw_nb15,
    split_features_target,
    validate_prepared_split,
)


@pytest.fixture
def train():
    return pd.DataFrame(
        {
            "id": range(1, 9),
            "proto": ["tcp", "udp", "tcp", "udp", "tcp", "udp", "tcp", "udp"],
            "service": ["http", None, "http", "dns", "http", "dns", "http", "dns"],
            "state": ["FIN", "INT"] * 4,
            "sbytes": [2, 4, None, 8, 10, 12, 14, 16],
            "attack_cat": ["Normal", "Generic"] * 4,
            "label": [0, 1] * 4,
        }
    )


def test_load_official_filenames_and_report_duplicates(tmp_path, train):
    original_train = pd.concat([train, train.iloc[[0]]], ignore_index=True)
    original_test = train.iloc[:2]
    original_train.to_csv(tmp_path / TRAIN_FILENAME, index=False)
    original_test.to_csv(tmp_path / TEST_FILENAME, index=False)

    loaded_train, loaded_test = load_unsw_nb15(tmp_path)
    stats = dataset_statistics(loaded_train)

    assert stats.summary.rows == 9
    assert stats.summary.columns == 7
    assert stats.summary.duplicate_rows == 1
    assert stats.summary.missing_values == 2
    assert stats.missing_by_column["sbytes"] == 1
    assert stats.dtypes["sbytes"] == "float64"
    assert stats.labels.to_dict() == {0: 5, 1: 4}
    assert stats.attack_categories.to_dict() == {"Normal": 5, "Generic": 4}
    prepared = prepare_unsw_nb15(loaded_train, loaded_test)
    assert prepared.train.features.shape[0] == 9
    pd.testing.assert_series_equal(loaded_test["label"], original_test["label"])


def test_missing_files_include_manual_download_instructions(tmp_path):
    with pytest.raises(FileNotFoundError) as error:
        load_unsw_nb15(tmp_path)
    for part in (TRAIN_FILENAME, TEST_FILENAME, DATASET_URL, str(tmp_path)):
        assert part in str(error.value)


@pytest.mark.parametrize("column", ["label", "attack_cat", "proto", "service", "state"])
def test_schema_requires_each_documented_column(train, column):
    with pytest.raises(ValueError, match=column):
        validate_schema(train.drop(columns=column))


@pytest.mark.parametrize("label", [None, 2])
def test_schema_rejects_invalid_labels(train, label):
    train.loc[0, "label"] = label
    with pytest.raises(ValueError, match="label"):
        validate_schema(train)


def test_prepare_fits_only_on_train_and_encodes_unknown_categories(train):
    test = train.iloc[[3, 0]].copy()
    test["sbytes"] = [10000, None]
    test["proto"] = ["icmp", "tcp"]
    test = test[test.columns[::-1]]
    original_labels = test["label"].copy()

    prepared = prepare_unsw_nb15(train, test)

    assert prepared.validation is None
    assert isspmatrix_csr(prepared.test.features)
    assert prepared.train.features.shape[1] == prepared.test.features.shape[1]
    features, labels = split_features_target(train)
    assert set(features.columns) == {"sbytes", "proto", "service", "state"}
    pd.testing.assert_series_equal(labels, train["label"])
    pd.testing.assert_series_equal(prepared.test.labels, original_labels)
    pd.testing.assert_series_equal(test["label"], original_labels)
    numeric = prepared.preprocessor.named_transformers_["numeric"]
    assert numeric.named_steps["simpleimputer"].statistics_ == [10]
    expected = train["sbytes"].fillna(10).to_numpy()
    np.testing.assert_allclose(numeric.named_steps["standardscaler"].mean_, [expected.mean()])
    np.testing.assert_allclose(numeric.named_steps["standardscaler"].var_, [expected.var()])

    proto_columns = [
        index for index, name in enumerate(prepared.feature_names)
        if name.startswith("categorical__proto_")
    ]
    assert len(proto_columns) == 2
    assert prepared.test.features[0, proto_columns].nnz == 0
    assert prepared.test.features[1, proto_columns].nnz == 1
    assert "categorical__service___missing__" in prepared.feature_names


def test_validation_is_stratified_and_excluded_from_fitting(train):
    protocols = [f"proto_{index}" for index in train.index]
    train["proto"] = protocols
    test = train.iloc[:2].reset_index(drop=True)
    test["proto"] = ["test_only", "test_only"]

    prepared = prepare_unsw_nb15(train, test, validation_size=0.25, scale_numeric=False)

    assert prepared.validation is not None
    fit_rows = prepared.train.labels.index
    validation_rows = prepared.validation.labels.index
    assert set(fit_rows).isdisjoint(validation_rows)
    assert set(fit_rows) | set(validation_rows) == set(train.index)
    assert prepared.validation.labels.value_counts().to_dict() == {0: 1, 1: 1}
    pd.testing.assert_series_equal(prepared.test.labels, test["label"])
    numeric = prepared.preprocessor.named_transformers_["numeric"]
    assert numeric.named_steps["simpleimputer"].statistics_ == [
        train.loc[fit_rows, "sbytes"].median()
    ]
    encoder = prepared.preprocessor.named_transformers_["categorical"].named_steps["onehotencoder"]
    assert set(encoder.categories_[0]) == set(train.loc[fit_rows, "proto"])


def test_prepare_rejects_incompatible_feature_columns(train):
    test = train.rename(columns={"sbytes": "other"})
    with pytest.raises(ValueError, match="Train and test feature columns differ"):
        prepare_unsw_nb15(train, test)


def test_validate_prepared_split_rejects_nonfinite_data_and_changed_target(train):
    prepared = prepare_unsw_nb15(train, train.iloc[:2])
    split = prepared.test
    width = split.features.shape[1]
    with pytest.raises(ValueError, match="dimensions"):
        validate_prepared_split(split, split.labels, width + 1)
    with pytest.raises(ValueError, match="labels differ"):
        validate_prepared_split(split, split.labels.iloc[::-1], width)
    damaged = split.features.copy()
    damaged.data[0] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        validate_prepared_split(PreparedSplit(damaged, split.labels), split.labels, width)


def test_prepare_keeps_features_with_no_observed_training_values(train):
    test = train.iloc[:2].copy()
    train["service"] = pd.NA
    train["sbytes"] = pd.NA

    prepared = prepare_unsw_nb15(train, test, scale_numeric=False)

    numeric_index = list(prepared.feature_names).index("numeric__sbytes")
    assert not prepared.train.features[:, numeric_index].toarray().any()
    np.testing.assert_array_equal(
        prepared.test.features[:, numeric_index].toarray().ravel(), [2, 4]
    )
    assert "categorical__service___missing__" in prepared.feature_names


def test_prepare_rejects_nonnumeric_traffic_measurement(train):
    test = train.iloc[:2].copy()
    test["sbytes"] = ["invalid", "4"]
    with pytest.raises(ValueError, match="invalid"):
        prepare_unsw_nb15(train, test)
