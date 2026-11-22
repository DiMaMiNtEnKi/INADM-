"""Train and score a novelty detector using normal training records."""

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_curve

from inadm.features.preprocessing import PreparedSplit


def fit_isolation_forest(
    train: PreparedSplit,
    *,
    n_estimators: int = 100,
    max_samples: int | float | str = "auto",
    contamination: float | str = "auto",
    random_state: int = 42,
) -> IsolationForest:
    """Fit the forest on rows with label 0 only."""
    normal = train.labels.to_numpy() == 0
    if len(normal) != train.features.shape[0]:
        raise ValueError("Training features and labels have different row counts.")
    if not normal.any():
        raise ValueError("Isolation Forest requires normal training records (label=0).")
    model = IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        contamination=contamination,
        random_state=random_state,
        n_jobs=1,
    )
    model.fit(train.features[normal])
    return model


def anomaly_scores(model: IsolationForest, features: csr_matrix) -> np.ndarray:
    """Return scores where larger values indicate greater anomaly."""
    return -model.score_samples(features)


def classify_scores(scores: np.ndarray, threshold: float) -> np.ndarray:
    """Classify scores at or above the threshold as anomalies (label 1)."""
    return (np.asarray(scores) >= threshold).astype(np.int8)


def select_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Maximize positive-class F1 on validation, favoring higher thresholds on ties."""
    if set(labels) != {0, 1}:
        raise ValueError("Threshold selection requires both classes in validation.")
    precision, recall, thresholds = precision_recall_curve(labels, scores, pos_label=1)
    # The final precision/recall point has no corresponding threshold.
    precision, recall = precision[:-1], recall[:-1]
    denominator = precision + recall
    f1 = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    return float(thresholds[len(f1) - 1 - np.argmax(f1[::-1])])
