"""Load trusted local INADM artifacts and predict with their fitted transformers."""

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.utils.validation import check_is_fitted

from inadm.features.preprocessing import EXCLUDED_FEATURES, transform_features
from inadm.models.autoencoder import Autoencoder, reconstruction_errors
from inadm.models.isolation_forest import anomaly_scores, classify_scores
from inadm.models.random_forest import anomaly_probabilities

MODEL_FILES = {
    "isolation_forest": ("isolation_forest.joblib",),
    "random_forest": ("random_forest.joblib",),
    "autoencoder": ("autoencoder_config.json", "autoencoder.pt", "autoencoder_preprocessor.joblib"),
}
MODEL_NAMES = {
    "isolation_forest": "Isolation Forest",
    "random_forest": "Random Forest",
    "autoencoder": "Autoencoder",
}


@dataclass(frozen=True)
class PredictionBatch:
    scores: np.ndarray
    labels: np.ndarray


@dataclass(frozen=True)
class Predictor:
    model: IsolationForest | RandomForestClassifier | Autoencoder
    preprocessor: ColumnTransformer
    threshold: float
    config: dict

    def predict(self, frame: pd.DataFrame, *, batch_size: int = 256) -> PredictionBatch:
        if not frame.columns.is_unique:
            raise ValueError("Input column names must be unique.")
        features = frame.drop(columns=list(EXCLUDED_FEATURES), errors="ignore")
        expected = self.preprocessor.feature_names_in_.tolist()
        missing = sorted(set(expected).difference(features.columns))
        extra = sorted(set(features.columns).difference(expected))
        if missing or extra:
            raise ValueError(f"Incompatible feature columns. Missing: {missing}. Extra: {extra}.")
        transformed = transform_features(self.preprocessor, features[expected])

        if isinstance(self.model, IsolationForest):
            scores = anomaly_scores(self.model, transformed)
        elif isinstance(self.model, RandomForestClassifier):
            scores = anomaly_probabilities(self.model, transformed)
        else:
            scores = reconstruction_errors(self.model, transformed, batch_size)
        if not np.isfinite(scores).all():
            raise ValueError("The model returned non-finite anomaly scores.")
        return PredictionBatch(scores, classify_scores(scores, self.threshold))


def load_predictor(models_dir: Path, model_key: str) -> Predictor:
    """Load fixed artifact names from an explicitly trusted local directory."""
    if model_key not in MODEL_FILES:
        raise ValueError(f"Unknown model: {model_key}")
    root = models_dir.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Model directory unavailable: {root}")
    # A configured directory is trusted by the caller. Reject links outside it.
    paths = [(root / name).resolve() for name in MODEL_FILES[model_key]]
    if any(not path.is_relative_to(root) for path in paths):
        raise ValueError("A model artifact points outside the configured models directory.")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Model artifact missing: {path}")

    try:
        if model_key == "autoencoder":
            metadata = json.loads(paths[0].read_text(encoding="utf-8"))
            shape = metadata["config"]
            model = Autoencoder(shape["input_dim"], tuple(shape["hidden_dims"]), shape["latent_dim"])
            model.load_state_dict(torch.load(paths[1], map_location="cpu", weights_only=True))
            model.eval()
            preprocessor = joblib.load(paths[2])
            input_dim = shape["input_dim"]
        else:
            metadata = joblib.load(paths[0])
            model = metadata["model"]
            expected_type = IsolationForest if model_key == "isolation_forest" else RandomForestClassifier
            if not isinstance(model, expected_type):
                raise ValueError(f"Expected a fitted {MODEL_NAMES[model_key]} model.")
            check_is_fitted(model)
            preprocessor = metadata["preprocessor"]
            input_dim = model.n_features_in_

        if not isinstance(preprocessor, ColumnTransformer):
            raise ValueError("Expected a fitted column transformer.")
        check_is_fitted(preprocessor, attributes=["feature_names_in_", "transformers_"])
        names = preprocessor.get_feature_names_out().tolist()
        if input_dim != len(names) or metadata.get("feature_names", names) != names:
            raise ValueError("Model and preprocessor feature schemas do not match.")
        config = metadata.get("config", {})
        if not isinstance(config, dict):
            raise ValueError("Expected a model configuration object.")
        threshold = float(metadata["threshold"])
        if not np.isfinite(threshold):
            raise ValueError("The saved threshold must be finite.")
    except (OSError, ValueError, EOFError, KeyError, TypeError, AttributeError,
            ImportError, IndexError, RuntimeError, pickle.UnpicklingError) as error:
        raise ValueError(f"Cannot load {MODEL_NAMES[model_key]} artifacts: {error}") from error
    return Predictor(model, preprocessor, threshold, config)
