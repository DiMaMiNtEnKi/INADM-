"""Compute binary anomaly detection metrics and diagnostic figures."""

import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_predictions(
    labels: np.ndarray, predictions: np.ndarray, scores: np.ndarray
) -> dict[str, float | list[list[int]]]:
    """Evaluate label 1 as positive, taking AUC metrics from continuous scores."""
    if set(labels) != {0, 1}:
        raise ValueError("Evaluation requires both normal and anomalous records.")
    if not set(predictions).issubset({0, 1}):
        raise ValueError("Predictions must contain only 0 and 1.")
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, _, _ = matrix.ravel()
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "confusion_matrix": matrix.tolist(),
        "false_positive_rate": float(fp / (tn + fp)),
    }


def evaluation_figures(
    labels: np.ndarray, scores: np.ndarray, matrix: list[list[int]],
    *, model_name: str = "Isolation Forest",
) -> dict[str, go.Figure]:
    """Build ROC, precision-recall, and confusion matrix figures."""
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    precision, recall, _ = precision_recall_curve(labels, scores, pos_label=1)
    roc = go.Figure(go.Scatter(x=fpr, y=tpr, mode="lines", name=model_name))
    roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random baseline")
    roc.update_layout(title="ROC curve", xaxis_title="False positive rate",
                      yaxis_title="True positive rate")
    pr = go.Figure(go.Scatter(x=recall, y=precision, mode="lines"))
    pr.update_layout(title="Precision-recall curve", xaxis_title="Recall",
                     yaxis_title="Precision")

    classes = ["Normal (0)", "Anomaly (1)"]
    confusion = go.Figure(go.Heatmap(z=matrix, x=classes, y=classes, texttemplate="%{z}"))
    confusion.update_layout(title="Confusion matrix", xaxis_title="Predicted label",
                            yaxis_title="True label")
    confusion.update_yaxes(autorange="reversed")
    return {"roc": roc, "precision_recall": pr, "confusion_matrix": confusion}
