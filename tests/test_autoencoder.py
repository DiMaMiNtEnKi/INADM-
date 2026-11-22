import json
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

from inadm.data.unsw_nb15 import TEST_FILENAME, TRAIN_FILENAME
from inadm.evaluation.compare_models import compare_reports, main as compare_main
from inadm.evaluation.metrics import evaluate_predictions
from inadm.features.preprocessing import PreparedSplit, prepare_unsw_nb15
from inadm.models.autoencoder import (
    Autoencoder,
    TrainingConfig,
    fit_autoencoder,
    reconstruction_errors,
)
from inadm.models.isolation_forest import classify_scores, select_threshold
from inadm.models.train_autoencoder import run_experiment


def test_dimensions_and_reconstruction_mse_in_batches(monkeypatch):
    model = Autoencoder(3, (5, 4), 2)
    assert model.encoder(torch.zeros(7, 3)).shape == (7, 2)
    assert model.decoder(torch.zeros(7, 2)).shape == (7, 3)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

    features = csr_matrix([[1, 2, 3], [0, 0, 0], [4, 0, 2]])
    original = csr_matrix.toarray
    batch_sizes = []

    def record(matrix, *args, **kwargs):
        batch_sizes.append(matrix.shape[0])
        return original(matrix, *args, **kwargs)

    monkeypatch.setattr(csr_matrix, "toarray", record)
    np.testing.assert_allclose(reconstruction_errors(model, features, 2), [14 / 3, 0, 20 / 3])
    assert batch_sizes == [2, 1]


def test_training_and_early_stopping_ignore_anomalous_rows(monkeypatch):
    labels = pd.Series([0, 1, 0])
    split = PreparedSplit(csr_matrix([[1, 2], [100, 100], [2, 3]]), labels)
    changed = PreparedSplit(csr_matrix([[1, 2], [-999, -999], [2, 3]]), labels)
    config = TrainingConfig(hidden_dims=(4,), latent_dim=2, epochs=3, batch_size=1)
    first, first_history = fit_autoencoder(split, split, config)
    second, second_history = fit_autoencoder(changed, changed, config)
    assert first_history == second_history
    for name, tensor in first.state_dict().items():
        torch.testing.assert_close(tensor, second.state_dict()[name], rtol=0, atol=0)

    monkeypatch.setattr(torch.optim.Adam, "step", lambda self: None)
    _, stopped = fit_autoencoder(
        split, split, TrainingConfig(epochs=5, patience=1, batch_size=1)
    )
    assert stopped.best_epoch == 1
    assert len(stopped.validation_loss) == 2


@pytest.fixture
def splits(tmp_path):
    def frame(count):
        labels = np.arange(count) % 2
        return pd.DataFrame({
            "id": np.arange(count),
            "proto": np.where(labels, "udp", "tcp"),
            "service": "http",
            "state": "FIN",
            "bytes": np.linspace(1, 2, count) + 10 * labels,
            "label": labels,
            "attack_cat": np.where(labels, "Generic", "Normal"),
        })

    train, test = frame(40), frame(12)
    train.to_csv(tmp_path / TRAIN_FILENAME, index=False)
    test.to_csv(tmp_path / TEST_FILENAME, index=False)
    return train, test


def test_fixed_threshold_and_model_do_not_depend_on_test(tmp_path, splits):
    train, test = splits
    config = TrainingConfig(hidden_dims=(5,), latent_dim=2, epochs=2, batch_size=4)
    models = tmp_path / "models"
    reports = tmp_path / "reports"
    first = run_experiment(tmp_path, models, reports, config)
    original = torch.load(models / "autoencoder.pt", map_location="cpu", weights_only=True)
    metadata = json.loads((models / "autoencoder_config.json").read_text(encoding="utf-8"))
    shape = metadata["config"]
    model = Autoencoder(shape["input_dim"], tuple(shape["hidden_dims"]), shape["latent_dim"])
    model.load_state_dict(original)
    preprocessor = joblib.load(models / "autoencoder_preprocessor.joblib")
    prepared = prepare_unsw_nb15(train, test, validation_size=0.2, random_state=42)
    validation = prepared.validation
    assert validation is not None
    assert preprocessor.get_feature_names_out().tolist() == metadata["feature_names"]
    assert preprocessor.named_transformers_["numeric"].named_steps[
        "simpleimputer"
    ].statistics_[0] == pytest.approx(train.loc[prepared.train.labels.index, "bytes"].median())

    validation_scores = reconstruction_errors(model, validation.features, config.batch_size)
    threshold = select_threshold(validation.labels.to_numpy(), validation_scores)
    assert metadata["threshold"] == first["threshold"] == threshold
    scores = reconstruction_errors(model, prepared.test.features, config.batch_size)
    assert first["test"] == evaluate_predictions(
        prepared.test.labels.to_numpy(), classify_scores(scores, threshold), scores
    )

    test.assign(proto="test_only", bytes=9999, label=1 - test["label"]).to_csv(
        tmp_path / TEST_FILENAME, index=False
    )
    second = run_experiment(tmp_path, models, reports, config)
    assert first["history"] == second["history"]
    assert first["validation"] == second["validation"]
    assert first["threshold"] == second["threshold"]
    assert first["test"] != second["test"]
    repeated = torch.load(models / "autoencoder.pt", map_location="cpu", weights_only=True)
    for name, tensor in original.items():
        torch.testing.assert_close(tensor, repeated[name], rtol=0, atol=0)


def test_autoencoder_cli_writes_requested_artifacts(tmp_path, splits):
    result = subprocess.run(
        [sys.executable, "-m", "inadm.models.train_autoencoder", "--raw-dir", str(tmp_path),
         "--hidden-dims", "5", "--latent-dim", "2", "--epochs", "2", "--batch-size", "4"],
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    for filename in ("autoencoder.pt", "autoencoder_preprocessor.joblib", "autoencoder_config.json"):
        assert (tmp_path / "models" / filename).is_file()
    reports = tmp_path / "reports" / "autoencoder"
    result = json.loads((reports / "metrics.json").read_text(encoding="utf-8"))
    assert result["rows"] == {
        "train": 32, "train_normal": 16, "validation": 8, "validation_normal": 4, "test": 12,
    }
    assert result["history"]["best_epoch"] in (1, 2)
    for filename in (
        "summary.md", "loss.html", "roc.html", "precision_recall.html",
        "confusion_matrix.html", "reconstruction_error.html", "plotly.min.js",
    ):
        assert (reports / filename).is_file()


def test_three_model_comparison_and_incompatible_reports(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    labels = np.array([0, 0, 1, 1])
    paths = [tmp_path / "reports" / name / "metrics.json"
             for name in ("isolation_forest", "random_forest", "autoencoder")]
    for path, values in zip(
        paths, ([0.1, 0.8, 0.3, 0.9], [0.1, 0.2, 0.8, 0.9], [0.1, 0.2, 0.3, 0.9])
    ):
        path.parent.mkdir(parents=True)
        scores = np.array(values)
        path.write_text(json.dumps({
            "rows": {"test": len(labels)},
            "config": {"validation_size": 0.2, "split_random_state": 42, "scale_numeric": True},
            "test": evaluate_predictions(labels, classify_scores(scores, 0.5), scores),
        }), encoding="utf-8")

    assert compare_main([]) == 0
    output = tmp_path / "reports" / "model_comparison.csv"
    table = pd.read_csv(output).set_index("metric")
    assert table.loc["f1", "autoencoder"] == pytest.approx(2 / 3)
    assert table.loc["f1", "autoencoder_minus_random"] == pytest.approx(-1 / 3)
    assert compare_main([
        "--isolation-metrics", str(paths[0]), "--random-metrics", str(paths[1]),
        "--autoencoder-metrics", str(paths[2]),
    ]) == 0
    assert "autoencoder" in pd.read_csv(output)
    assert compare_main(["--two-models"]) == 0
    assert "autoencoder" not in pd.read_csv(output)

    report = json.loads(paths[2].read_text(encoding="utf-8"))
    report["rows"]["test"] += 1
    paths[2].write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="test row counts"):
        compare_reports(*paths[:2], autoencoder_path=paths[2])
    report["rows"]["test"] -= 1
    report["config"]["split_random_state"] = 7
    paths[2].write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="split_random_state"):
        compare_reports(*paths[:2], autoencoder_path=paths[2])
    paths[2].unlink()
    assert compare_main([]) == 0
    assert "autoencoder" not in pd.read_csv(output)
    assert compare_main(["--autoencoder-metrics", str(paths[2])]) == 1
