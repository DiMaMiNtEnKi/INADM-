"""Train and evaluate a CPU Autoencoder on UNSW-NB15."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import joblib
import plotly.graph_objects as go
import torch

from inadm.data.unsw_nb15 import load_unsw_nb15
from inadm.evaluation.metrics import evaluate_predictions, evaluation_figures
from inadm.features.preprocessing import prepare_unsw_nb15
from inadm.models.autoencoder import TrainingConfig, fit_autoencoder, reconstruction_errors
from inadm.models.isolation_forest import classify_scores, select_threshold


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_experiment(
    raw_dir: Path,
    models_dir: Path,
    reports_dir: Path,
    config: TrainingConfig = TrainingConfig(),
) -> dict:
    """Use normal validation loss for checkpointing and all validation labels for F1."""
    train, test = load_unsw_nb15(raw_dir)
    settings = {
        **asdict(config), "validation_size": 0.2, "split_random_state": 42, "scale_numeric": True
    }
    prepared = prepare_unsw_nb15(
        train, test, validation_size=settings["validation_size"],
        random_state=settings["split_random_state"], scale_numeric=settings["scale_numeric"],
    )
    validation = prepared.validation
    if validation is None:
        raise RuntimeError("The Autoencoder experiment requires a validation split.")
    feature_names = prepared.feature_names.tolist()
    settings["input_dim"] = len(feature_names)

    model, history = fit_autoencoder(prepared.train, validation, config)
    validation_labels = validation.labels.to_numpy()
    validation_scores = reconstruction_errors(model, validation.features, config.batch_size)
    threshold = select_threshold(validation_labels, validation_scores)
    validation_metrics = evaluate_predictions(
        validation_labels, classify_scores(validation_scores, threshold), validation_scores
    )

    test_labels = prepared.test.labels.to_numpy()
    test_scores = reconstruction_errors(model, prepared.test.features, config.batch_size)
    test_metrics = evaluate_predictions(
        test_labels, classify_scores(test_scores, threshold), test_scores
    )
    result = {
        "config": settings,
        "threshold": threshold,
        "rows": {
            "train": len(prepared.train.labels),
            "train_normal": int(prepared.train.labels.eq(0).sum()),
            "validation": len(validation.labels),
            "validation_normal": int(validation.labels.eq(0).sum()),
            "test": len(prepared.test.labels),
        },
        "history": asdict(history),
        "validation": validation_metrics,
        "test": test_metrics,
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), models_dir / "autoencoder.pt")
    joblib.dump(prepared.preprocessor, models_dir / "autoencoder_preprocessor.joblib", compress=3)
    _write_json(models_dir / "autoencoder_config.json", {
        "config": settings, "threshold": threshold, "feature_names": feature_names,
    })

    reports_dir.mkdir(parents=True, exist_ok=True)
    _write_json(reports_dir / "metrics.json", result)
    figures = evaluation_figures(
        test_labels, test_scores, test_metrics["confusion_matrix"], model_name="Autoencoder"
    )
    epochs = list(range(1, len(history.train_loss) + 1))
    loss = go.Figure()
    loss.add_scatter(x=epochs, y=history.train_loss, name="Normal train")
    loss.add_scatter(x=epochs, y=history.validation_loss, name="Normal validation")
    loss.add_vline(x=history.best_epoch, line_dash="dash")
    loss.update_layout(title="Reconstruction loss by epoch", xaxis_title="Epoch", yaxis_title="MSE")
    figures["loss"] = loss

    errors = go.Figure()
    for label, name in ((0, "Normal"), (1, "Anomaly")):
        errors.add_histogram(x=test_scores[test_labels == label], name=name, opacity=0.65,
                             histnorm="probability", bingroup="reconstruction")
    errors.add_vline(x=threshold, line_dash="dash")
    errors.update_layout(title="Test reconstruction errors", xaxis_title="MSE",
                         yaxis_title="Fraction of class", barmode="overlay")
    figures["reconstruction_error"] = errors
    for name, figure in figures.items():
        figure.write_html(reports_dir / f"{name}.html", include_plotlyjs="directory")

    (reports_dir / "summary.md").write_text(
        "# Autoencoder on UNSW-NB15\n\n"
        f"Best epoch by normal validation MSE: {history.best_epoch} of {len(epochs)}\n\n"
        f"Threshold selected by validation anomaly F1: {threshold:.8g}\n\n"
        f"Validation F1: {validation_metrics['f1']:.4f}\n\n"
        f"Test F1: {test_metrics['f1']:.4f}\n\n"
        f"Test ROC-AUC: {test_metrics['roc_auc']:.4f}\n\n"
        f"Test Average Precision: {test_metrics['average_precision']:.4f}\n",
        encoding="utf-8",
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/autoencoder"))
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=(64, 32))
    parser.add_argument("--latent-dim", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args(argv)
    config = TrainingConfig(
        hidden_dims=tuple(args.hidden_dims), latent_dim=args.latent_dim,
        learning_rate=args.learning_rate, epochs=args.epochs, batch_size=args.batch_size,
        patience=args.patience, random_state=args.random_state,
    )
    try:
        run_experiment(args.raw_dir, args.models_dir, args.reports_dir, config)
    except (OSError, ValueError) as error:
        print(f"Autoencoder experiment failed: {error}", file=sys.stderr)
        return 1
    print(f"Saved Autoencoder artifacts to {args.models_dir} and {args.reports_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
