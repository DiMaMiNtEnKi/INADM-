import json
import subprocess
import sys
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest

from inadm.data.unsw_nb15 import TEST_FILENAME, TRAIN_FILENAME
from inadm.evaluation.compare_models import compare_reports, main as compare_main
from inadm.evaluation.metrics import evaluate_predictions
from inadm.features.preprocessing import prepare_unsw_nb15
from inadm.models.isolation_forest import classify_scores, select_threshold
from inadm.models.random_forest import (
    anomaly_probabilities,
    fit_random_forest,
    ranked_feature_importances,
)
from inadm.models.train_random_forest import ExperimentConfig, run_experiment


@pytest.fixture
def splits(tmp_path):
    def make_split(count):
        labels = np.arange(count) % 2
        return pd.DataFrame({
            "id": np.arange(count),
            "proto": np.where(labels, "udp", "tcp"),
            "service": "http",
            "state": "FIN",
            "bytes": np.arange(count) + labels * 100,
            "label": labels,
            "attack_cat": np.where(labels, "Generic", "Normal"),
        })

    train, test = make_split(60), make_split(20)
    train.to_csv(tmp_path / TRAIN_FILENAME, index=False)
    test.to_csv(tmp_path / TEST_FILENAME, index=False)
    return train, test


def test_anomaly_probabilities_follow_fitted_class_order():
    classifier = SimpleNamespace(
        classes_=np.array([1, 0]), predict_proba=lambda _: np.array([[0.8, 0.2]])
    )
    np.testing.assert_array_equal(anomaly_probabilities(classifier, None), [0.8])


def test_model_fits_both_classes_and_ranks_transformed_features(splits):
    train, test = splits
    prepared = prepare_unsw_nb15(train, test)
    config = {"n_estimators": 10, "random_state": 7, "max_depth": 3, "class_weight": "balanced"}
    model = fit_random_forest(prepared.train, **config)
    repeated = fit_random_forest(prepared.train, **config)

    np.testing.assert_array_equal(model.classes_, [0, 1])
    assert model.max_depth == 3
    assert model.class_weight == "balanced"
    expected = model.predict_proba(prepared.test.features)[:, 1]
    np.testing.assert_array_equal(anomaly_probabilities(model, prepared.test.features), expected)
    np.testing.assert_array_equal(anomaly_probabilities(repeated, prepared.test.features), expected)
    assert expected[1] > expected[0]
    assert all(name.split("__")[-1] not in {"id", "label", "attack_cat"}
               for name in prepared.feature_names)

    importance = ranked_feature_importances(model, prepared.feature_names, limit=3)
    assert len(importance) == 3
    assert [value for _, value in importance] == sorted(
        model.feature_importances_, reverse=True
    )[:3]
    for name, value in importance:
        index = prepared.feature_names.tolist().index(name)
        assert value == model.feature_importances_[index]


def test_threshold_and_model_are_independent_of_official_test(tmp_path, splits):
    train, test = splits
    config = ExperimentConfig(n_estimators=10, random_state=7)
    reports = tmp_path / "reports"
    original = run_experiment(tmp_path, tmp_path / "models1", reports, config)
    test.assign(proto="test_only", bytes=-100000, label=1 - test["label"]).to_csv(
        tmp_path / TEST_FILENAME, index=False
    )
    altered = run_experiment(tmp_path, tmp_path / "models2", reports, config)
    assert original["threshold"] == altered["threshold"]
    assert original["validation"] == altered["validation"]
    assert original["test"] != altered["test"]

    prepared = prepare_unsw_nb15(train, test, validation_size=0.2, random_state=42)
    validation = prepared.validation
    assert validation is not None
    assert set(validation.labels.index).isdisjoint(prepared.train.labels.index)
    bundles = [
        joblib.load(tmp_path / directory / "random_forest.joblib")
        for directory in ("models1", "models2")
    ]
    validation_scores = anomaly_probabilities(bundles[0]["model"], validation.features)
    threshold = select_threshold(validation.labels.to_numpy(), validation_scores)
    assert original["threshold"] == threshold
    for bundle in bundles:
        assert bundle["threshold"] == threshold
        assert bundle["config"] == original["config"]
        assert bundle["feature_names"] == prepared.feature_names.tolist()
        numeric = bundle["preprocessor"].named_transformers_["numeric"]
        assert numeric.named_steps["simpleimputer"].statistics_[0] == pytest.approx(
            train.loc[prepared.train.labels.index, "bytes"].median()
        )
        np.testing.assert_array_equal(
            anomaly_probabilities(bundle["model"], validation.features), validation_scores
        )

    predictions = classify_scores(validation_scores, threshold)
    assert original["validation"] == evaluate_predictions(
        validation.labels.to_numpy(), predictions, validation_scores
    )


def test_module_writes_requested_artifacts(tmp_path, splits):
    result = subprocess.run(
        [sys.executable, "-m", "inadm.models.train_random_forest", "--raw-dir", str(tmp_path),
         "--n-estimators", "10", "--min-samples-leaf", "0.1", "--class-weight", "balanced"],
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "models" / "random_forest.joblib").is_file()
    reports = tmp_path / "reports" / "random_forest"
    metrics = json.loads((reports / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["config"]["min_samples_leaf"] == 0.1
    assert metrics["rows"] == {"train": 48, "validation": 12, "test": 20}
    for filename in (
        "summary.md", "roc.html", "precision_recall.html", "confusion_matrix.html",
        "feature_importance.html", "plotly.min.js",
    ):
        assert (reports / filename).is_file()
    assert "Random Forest" in (reports / "roc.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("unrelated_autoencoder", [False, True])
def test_comparison_reads_saved_metrics_and_preserves_reports(
    tmp_path, capsys, monkeypatch, unrelated_autoencoder,
):
    monkeypatch.chdir(tmp_path)
    config = {"validation_size": 0.2, "split_random_state": 42, "scale_numeric": True}
    labels = np.array([0, 0, 1, 1])
    paths = [tmp_path / name for name in ("isolation.json", "random.json")]
    for path, values in zip(paths, ([0.1, 0.8, 0.3, 0.9], [0.1, 0.2, 0.8, 0.9])):
        scores = np.array(values)
        path.write_text(json.dumps({
            "rows": {"test": len(labels)}, "config": config, "threshold": 0.5,
            "test": evaluate_predictions(labels, classify_scores(scores, 0.5), scores),
        }), encoding="utf-8")
    input_paths = paths.copy()
    if unrelated_autoencoder:
        unrelated = tmp_path / "reports" / "autoencoder" / "metrics.json"
        unrelated.parent.mkdir(parents=True)
        data = json.loads(paths[0].read_text(encoding="utf-8"))
        data["rows"]["test"] = 82_332
        unrelated.write_text(json.dumps(data), encoding="utf-8")
        input_paths.append(unrelated)
    originals = [path.read_bytes() for path in input_paths]
    output = tmp_path / "comparison.csv"
    args = ["--isolation-metrics", str(paths[0]), "--random-metrics", str(paths[1]),
            "--output", str(output)]

    assert compare_main(args) == 0
    assert "random_minus_isolation" in capsys.readouterr().out
    report = pd.read_csv(output).set_index("metric")
    assert "autoencoder" not in report.columns
    assert report.loc["f1", "random_minus_isolation"] == 0.5
    assert report.loc["false_positive_rate", "random_minus_isolation"] == -0.5
    assert [path.read_bytes() for path in input_paths] == originals
    with pytest.raises(ValueError, match="differs from the reference"):
        compare_reports(*paths, verify_isolation_reference=True)


def test_comparison_without_saved_report_does_not_create_csv(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "comparison.csv"
    assert compare_main([
        "--isolation-metrics", str(tmp_path / "missing.json"), "--output", str(output)
    ]) == 1
    assert "Saved metrics file not found" in capsys.readouterr().err
    assert not output.exists()
