"""Train and evaluate Random Forest on the official UNSW-NB15 split."""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import plotly.graph_objects as go

from inadm.data.unsw_nb15 import load_unsw_nb15
from inadm.evaluation.metrics import evaluate_predictions, evaluation_figures
from inadm.features.preprocessing import prepare_unsw_nb15
from inadm.models.isolation_forest import classify_scores, select_threshold
from inadm.models.random_forest import (
    anomaly_probabilities,
    fit_random_forest,
    ranked_feature_importances,
)


@dataclass(frozen=True)
class ExperimentConfig:
    n_estimators: int = 100
    max_depth: int | None = None
    min_samples_split: int | float = 2
    min_samples_leaf: int | float = 1
    class_weight: str | dict[int, float] | None = None
    random_state: int = 42


def run_experiment(
    raw_dir: Path,
    models_dir: Path,
    reports_dir: Path,
    config: ExperimentConfig = ExperimentConfig(),
) -> dict:
    """Fit the model, select an F1 threshold on validation, and evaluate test once."""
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
        raise RuntimeError("Random Forest requires a validation split.")

    model = fit_random_forest(prepared.train, **asdict(config))
    validation_labels = validation.labels.to_numpy()
    validation_scores = anomaly_probabilities(model, validation.features)
    threshold = select_threshold(validation_labels, validation_scores)
    validation_metrics = evaluate_predictions(
        validation_labels, classify_scores(validation_scores, threshold), validation_scores
    )

    test_labels = prepared.test.labels.to_numpy()
    test_scores = anomaly_probabilities(model, prepared.test.features)
    test_metrics = evaluate_predictions(
        test_labels, classify_scores(test_scores, threshold), test_scores
    )
    names = prepared.feature_names
    importance = ranked_feature_importances(model, names)
    result = {
        "config": settings,
        "threshold": threshold,
        "rows": {
            "train": len(prepared.train.labels),
            "validation": len(validation.labels),
            "test": len(prepared.test.labels),
        },
        "validation": validation_metrics,
        "test": test_metrics,
        "feature_importances": dict(importance),
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model, "preprocessor": prepared.preprocessor, "threshold": threshold,
            "feature_names": names.tolist(), "config": settings,
        },
        models_dir / "random_forest.joblib",
        compress=3,
    )
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    figures = evaluation_figures(
        test_labels, test_scores, test_metrics["confusion_matrix"], model_name="Random Forest"
    )
    features, scores = zip(*reversed(importance))
    figures["feature_importance"] = go.Figure(go.Bar(x=scores, y=features, orientation="h"))
    figures["feature_importance"].update_layout(
        title="Random Forest feature importance", xaxis_title="Impurity-based importance"
    )
    for name, figure in figures.items():
        figure.write_html(reports_dir / f"{name}.html", include_plotlyjs="directory")
    (reports_dir / "summary.md").write_text(
        "# Random Forest on UNSW-NB15\n\n"
        f"Training records (both classes): {result['rows']['train']}\n\n"
        f"Threshold selected by validation anomaly F1: {threshold:.8g}\n\n"
        f"Validation F1: {validation_metrics['f1']:.4f}\n\n"
        f"Test F1: {test_metrics['f1']:.4f}\n\n"
        f"Test ROC-AUC: {test_metrics['roc_auc']:.4f}\n\n"
        f"Test Average Precision: {test_metrics['average_precision']:.4f}\n",
        encoding="utf-8",
    )
    return result


def _sample_count(value: str) -> int | float:
    try:
        return int(value)
    except ValueError:
        return float(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/random_forest"))
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int)
    parser.add_argument("--min-samples-split", type=_sample_count, default=2)
    parser.add_argument("--min-samples-leaf", type=_sample_count, default=1)
    parser.add_argument("--class-weight", choices=["balanced", "balanced_subsample"])
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args(argv)
    config = ExperimentConfig(
        args.n_estimators, args.max_depth, args.min_samples_split, args.min_samples_leaf,
        args.class_weight, args.random_state,
    )
    try:
        run_experiment(args.raw_dir, args.models_dir, args.reports_dir, config)
    except (OSError, ValueError) as error:
        print(f"Random Forest experiment failed: {error}", file=sys.stderr)
        return 1
    print(f"Saved Random Forest artifacts to {args.models_dir} and {args.reports_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
