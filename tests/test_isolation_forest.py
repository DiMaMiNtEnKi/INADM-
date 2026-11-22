import json
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from inadm.data.unsw_nb15 import TEST_FILENAME, TRAIN_FILENAME
from inadm.evaluation.metrics import evaluate_predictions
from inadm.features.preprocessing import PreparedSplit, prepare_unsw_nb15
from inadm.models.isolation_forest import (
    anomaly_scores,
    classify_scores,
    fit_isolation_forest,
    select_threshold,
)
from inadm.models.train_isolation_forest import ExperimentConfig, run_experiment


@pytest.fixture
def splits():
    def make_split(count):
        labels = np.arange(count) % 2
        return pd.DataFrame(
            {
                "id": np.arange(count),
                "proto": np.where(labels, "udp", "tcp"),
                "service": "http",
                "state": "FIN",
                "bytes": np.linspace(1, 2, count) + labels * 10,
                "label": labels,
                "attack_cat": np.where(labels, "Generic", "Normal"),
            }
        )

    return make_split(60), make_split(20)


def test_fit_uses_only_normal_records_and_scores_point_outside_normal_range():
    normal = np.linspace(-1, 1, 24).reshape(-1, 1)
    train = PreparedSplit(
        csr_matrix(np.vstack([normal, [[100], [200]]])),
        pd.Series([0] * len(normal) + [1, 1]),
    )
    normals_only = PreparedSplit(csr_matrix(normal), pd.Series([0] * len(normal)))
    model = fit_isolation_forest(train, n_estimators=40, random_state=7)
    reference = fit_isolation_forest(normals_only, n_estimators=40, random_state=7)
    features = csr_matrix([[0], [100]])

    assert model.max_samples_ == len(normal)
    np.testing.assert_array_equal(anomaly_scores(model, features), anomaly_scores(reference, features))
    np.testing.assert_array_equal(anomaly_scores(model, features), -model.score_samples(features))
    assert anomaly_scores(model, features)[1] > anomaly_scores(model, features)[0]


def test_fit_requires_normal_records():
    train = PreparedSplit(csr_matrix([[1], [2]]), pd.Series([1, 1]))
    with pytest.raises(ValueError, match="requires normal"):
        fit_isolation_forest(train)


def test_threshold_optimizes_anomaly_f1_and_includes_equality():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.5, 0.6, 0.9])

    threshold = select_threshold(labels, scores)

    assert threshold == 0.6
    np.testing.assert_array_equal(classify_scores(scores, threshold), labels)


def test_tied_f1_prefers_higher_threshold():
    assert select_threshold(np.array([1, 0, 0, 1]), np.arange(4)) == 3


def test_metrics_use_anomaly_labels_and_continuous_scores():
    labels = np.array([0, 0, 1, 1])
    predictions = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.8, 0.3, 0.9])

    result = evaluate_predictions(labels, predictions, scores)

    assert result["confusion_matrix"] == [[1, 1], [1, 1]]
    for name in ("accuracy", "precision", "recall", "f1", "false_positive_rate"):
        assert result[name] == 0.5
    assert result["roc_auc"] == 0.75
    assert result["average_precision"] == pytest.approx(5 / 6)


def test_experiment_is_reproducible_and_test_does_not_affect_fitting(tmp_path, splits):
    train, test = splits
    train.to_csv(tmp_path / TRAIN_FILENAME, index=False)
    test.to_csv(tmp_path / TEST_FILENAME, index=False)
    config = ExperimentConfig(n_estimators=15, max_samples=0.75, random_state=7)
    first = run_experiment(tmp_path, tmp_path / "models1", tmp_path / "reports1", config)

    changed_test = test.assign(proto="test_only", label=1 - test["label"], bytes=10000)
    changed_test.to_csv(tmp_path / TEST_FILENAME, index=False)
    second = run_experiment(tmp_path, tmp_path / "models2", tmp_path / "reports2", config)

    prepared = prepare_unsw_nb15(train, test, validation_size=0.2, random_state=42)
    validation = prepared.validation
    assert validation is not None
    assert set(prepared.train.labels.index).isdisjoint(validation.labels.index)
    assert first["rows"] == {"train": 48, "train_normal": 24, "validation": 12, "test": 20}
    assert first["threshold"] == second["threshold"]
    assert first["validation"] == second["validation"]
    restored = [
        joblib.load(tmp_path / directory / "isolation_forest.joblib")
        for directory in ("models1", "models2")
    ]
    numeric = restored[0]["preprocessor"].named_transformers_["numeric"]
    expected_median = train.loc[prepared.train.labels.index, "bytes"].median()
    assert numeric.named_steps["simpleimputer"].statistics_[0] == pytest.approx(expected_median)
    for bundle in restored:
        assert bundle["threshold"] == first["threshold"]
        assert bundle["config"] == first["config"]
        assert list(bundle["preprocessor"].get_feature_names_out()) == list(prepared.feature_names)

    np.testing.assert_array_equal(
        anomaly_scores(restored[0]["model"], prepared.test.features),
        anomaly_scores(restored[1]["model"], prepared.test.features),
    )
    test_scores = anomaly_scores(restored[0]["model"], prepared.test.features)
    assert first["test"] == evaluate_predictions(
        prepared.test.labels.to_numpy(), classify_scores(test_scores, first["threshold"]), test_scores
    )


def test_training_module_writes_artifacts_from_synthetic_csv(tmp_path, splits):
    train, test = splits
    train.to_csv(tmp_path / TRAIN_FILENAME, index=False)
    test.to_csv(tmp_path / TEST_FILENAME, index=False)
    result = subprocess.run(
        [
            sys.executable, "-m", "inadm.models.train_isolation_forest",
            "--raw-dir", str(tmp_path), "--n-estimators", "12", "--max-samples", "0.75",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "models" / "isolation_forest.joblib").is_file()
    reports = tmp_path / "reports" / "isolation_forest"
    metrics = json.loads((reports / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["config"]["n_estimators"] == 12
    assert metrics["config"]["max_samples"] == 0.75
    for name in ("roc", "precision_recall", "confusion_matrix"):
        assert (reports / f"{name}.html").is_file()
    assert (reports / "plotly.min.js").is_file()
    assert (reports / "summary.md").is_file()
