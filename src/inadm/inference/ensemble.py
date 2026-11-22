"""Combine binary predictions without mixing model-specific score scales."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from inadm.inference.models import MODEL_NAMES, PredictionBatch, Predictor

STRATEGIES = {"majority": "Majority", "or": "OR (Any)", "and": "AND (All)"}


def vote(predictions: np.ndarray, strategy: str = "majority") -> tuple[np.ndarray, np.ndarray]:
    """Return anomaly vote counts and binary decisions for a rows × models array."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown voting strategy: {strategy}")
    if predictions.ndim != 2 or not 1 <= predictions.shape[1] <= len(MODEL_NAMES):
        raise ValueError("Select one, two, or three models.")
    if not np.isin(predictions, [0, 1]).all():
        raise ValueError("Model predictions must be binary.")
    count = predictions.shape[1]
    votes = predictions.sum(axis=1, dtype=np.int64)
    required = {"or": 1, "majority": count // 2 + 1, "and": count}[strategy]
    return votes, (votes >= required).astype(np.int8)


@dataclass(frozen=True)
class EnsembleBatch:
    models: dict[str, PredictionBatch]
    votes: np.ndarray
    decisions: np.ndarray


def predict_ensemble(
    predictors: Mapping[str, Predictor], frame: pd.DataFrame,
    strategy: str = "majority", *, batch_size: int = 256,
) -> EnsembleBatch:
    if not predictors or not set(predictors).issubset(MODEL_NAMES):
        raise ValueError("Select at least one supported model.")
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown voting strategy: {strategy}")
    predictions = {}
    for name, predictor in predictors.items():
        result = predictor.predict(frame, batch_size=batch_size)
        if result.labels.shape != (len(frame),) or result.scores.shape != (len(frame),):
            raise ValueError(f"{MODEL_NAMES[name]} returned an unexpected number of predictions.")
        predictions[name] = result
    votes, decisions = vote(np.column_stack([batch.labels for batch in predictions.values()]), strategy)
    return EnsembleBatch(predictions, votes, decisions)
