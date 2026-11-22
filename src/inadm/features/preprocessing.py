"""Fit UNSW-NB15 feature transformations on training rows only."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from inadm.data.unsw_nb15 import CATEGORICAL_FEATURES, validate_schema

EXCLUDED_FEATURES = ("id", "label", "attack_cat")


@dataclass(frozen=True)
class PreparedSplit:
    features: csr_matrix
    labels: pd.Series


@dataclass(frozen=True)
class PreparedDataset:
    train: PreparedSplit
    validation: PreparedSplit | None
    test: PreparedSplit
    preprocessor: ColumnTransformer

    @property
    def feature_names(self) -> np.ndarray:
        """Return column names in the same order as the prepared matrices."""
        return self.preprocessor.get_feature_names_out()


def split_features_target(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Extract features and retain the original label values and row index."""
    validate_schema(data)
    features = data.drop(columns=list(EXCLUDED_FEATURES), errors="ignore")
    return features, data["label"].copy()


def validate_prepared_split(
    split: PreparedSplit, expected_labels: pd.Series, feature_count: int
) -> None:
    """Check that a prepared split has finite features and preserves its target."""
    if feature_count < 1 or split.features.shape != (len(expected_labels), feature_count):
        raise ValueError("Prepared feature dimensions do not match the labels or schema.")
    if not np.isfinite(split.features.data).all():
        raise ValueError("Prepared features contain non-finite values.")
    if not split.labels.equals(expected_labels):
        raise ValueError("Prepared labels differ from the source labels or their order.")


def _numeric_values(data: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Convert numeric values while leaving missing cells available for imputation."""
    converted = data[columns].apply(pd.to_numeric, errors="raise")
    values = converted.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any():
        raise ValueError("UNSW-NB15 numeric features must not contain infinite values.")
    return values


def _prepare_frame(data: pd.DataFrame, numeric_columns: list[str]) -> pd.DataFrame:
    frame = data.copy()
    if numeric_columns:
        frame[numeric_columns] = _numeric_values(frame, numeric_columns)
    for column in CATEGORICAL_FEATURES:
        values = frame[column].astype("string").astype(object)
        frame[column] = values.where(values.notna(), np.nan)
    return frame


def transform_features(preprocessor: ColumnTransformer, features: pd.DataFrame) -> csr_matrix:
    """Normalize raw features and apply the fitted UNSW-NB15 preprocessor."""
    numeric_columns = [
        column for column in preprocessor.feature_names_in_ if column not in CATEGORICAL_FEATURES
    ]
    return csr_matrix(preprocessor.transform(_prepare_frame(features, numeric_columns)))


def prepare_unsw_nb15(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    validation_size: float | None = None,
    random_state: int = 42,
    scale_numeric: bool = True,
) -> PreparedDataset:
    """Prepare the official split, optionally holding validation rows out of train."""
    train_features, train_labels = split_features_target(train)
    test_features, test_labels = split_features_target(test)
    missing_in_test = train_features.columns.difference(test_features.columns)
    extra_in_test = test_features.columns.difference(train_features.columns)
    if len(missing_in_test) or len(extra_in_test):
        raise ValueError(
            "Train and test feature columns differ. "
            f"Missing in test: {missing_in_test.tolist()}. "
            f"Extra in test: {extra_in_test.tolist()}."
        )

    validation_features = validation_labels = None
    if validation_size is not None:
        if not 0 < validation_size < 1:
            raise ValueError("validation_size must be between 0 and 1, exclusive.")
        train_features, validation_features, train_labels, validation_labels = train_test_split(
            train_features,
            train_labels,
            test_size=validation_size,
            stratify=train_labels,
            random_state=random_state,
        )

    numeric_columns = [
        column for column in train_features.columns if column not in CATEGORICAL_FEATURES
    ]
    numeric_steps = [SimpleImputer(strategy="median", keep_empty_features=True)]
    if scale_numeric:
        numeric_steps.append(StandardScaler())
    preprocessor = ColumnTransformer(
        [
            ("numeric", make_pipeline(*numeric_steps), numeric_columns),
            (
                "categorical",
                make_pipeline(
                    SimpleImputer(
                        strategy="constant", fill_value="__missing__", keep_empty_features=True
                    ),
                    OneHotEncoder(handle_unknown="ignore"),
                ),
                list(CATEGORICAL_FEATURES),
            ),
        ],
        sparse_threshold=1.0,
    )

    preprocessor.fit(_prepare_frame(train_features, numeric_columns))
    feature_count = len(preprocessor.get_feature_names_out())

    def transform(features: pd.DataFrame, labels: pd.Series) -> PreparedSplit:
        prepared = PreparedSplit(transform_features(preprocessor, features), labels.copy())
        validate_prepared_split(prepared, labels, feature_count)
        return prepared

    prepared_train = transform(train_features, train_labels)
    prepared_validation = None
    if validation_features is not None and validation_labels is not None:
        prepared_validation = transform(validation_features, validation_labels)
    prepared_test = transform(test_features, test_labels)
    return PreparedDataset(prepared_train, prepared_validation, prepared_test, preprocessor)
