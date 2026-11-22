"""Fit a supervised Random Forest and score the anomaly class."""

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.ensemble import RandomForestClassifier

from inadm.features.preprocessing import PreparedSplit


def fit_random_forest(
    train: PreparedSplit,
    *,
    n_estimators: int = 100,
    max_depth: int | None = None,
    min_samples_split: int | float = 2,
    min_samples_leaf: int | float = 1,
    class_weight: str | dict[int, float] | None = None,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Fit a forest using both labeled classes in the training split."""
    if set(train.labels) != {0, 1}:
        raise ValueError("Random Forest training requires both classes (0 and 1).")
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=1,
    )
    return model.fit(train.features, train.labels)


def anomaly_probabilities(model: RandomForestClassifier, features: csr_matrix) -> np.ndarray:
    """Select the predict_proba column for label 1 by its fitted class index."""
    positive = np.flatnonzero(model.classes_ == 1)
    if positive.size != 1:
        raise ValueError("The fitted classifier must contain anomaly class 1.")
    return model.predict_proba(features)[:, positive[0]]


def ranked_feature_importances(
    model: RandomForestClassifier, names: np.ndarray, limit: int = 20
) -> list[tuple[str, float]]:
    """Return top impurity-based importances paired with transformed column names."""
    values = model.feature_importances_
    if len(names) != len(values):
        raise ValueError("Feature names do not match the forest input columns.")
    order = np.argsort(-values, kind="stable")[:limit]
    return [(str(names[index]), float(values[index])) for index in order]
