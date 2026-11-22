"""Run the UNSW-NB15 Isolation Forest experiment on CPU."""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib

from inadm.data.unsw_nb15 import load_unsw_nb15
from inadm.evaluation.metrics import evaluate_predictions, evaluation_figures
from inadm.features.preprocessing import prepare_unsw_nb15
from inadm.models.isolation_forest import (
    anomaly_scores,
    classify_scores,
    fit_isolation_forest,
    select_threshold,
)


@dataclass(frozen=True)
class ExperimentConfig:
    n_estimators: int = 100
    max_samples: int | float | str = "auto"
    contamination: float | str = "auto"
    random_state: int = 42


def run_experiment(
    raw_dir: Path,
    models_dir: Path,
    reports_dir: Path,
    config: ExperimentConfig = ExperimentConfig(),
) -> dict:
    """Train on normal traffic, select a validation threshold, and report test metrics."""
    train, test = load_unsw_nb15(raw_dir)
    validation_size = 0.2
    split_random_state = 42
    prepared = prepare_unsw_nb15(
        train, test, validation_size=validation_size, random_state=split_random_state
    )
    validation = prepared.validation
    if validation is None:
        raise RuntimeError("The experiment requires a validation split.")

    model = fit_isolation_forest(prepared.train, **asdict(config))
    validation_labels = validation.labels.to_numpy()
    validation_scores = anomaly_scores(model, validation.features)
    threshold = select_threshold(validation_labels, validation_scores)
    validation_metrics = evaluate_predictions(
        validation_labels, classify_scores(validation_scores, threshold), validation_scores
    )

    test_labels = prepared.test.labels.to_numpy()
    test_scores = anomaly_scores(model, prepared.test.features)
    test_metrics = evaluate_predictions(
        test_labels, classify_scores(test_scores, threshold), test_scores
    )
    settings = {
        **asdict(config),
        "validation_size": validation_size,
        "split_random_state": split_random_state,
        "scale_numeric": True,
    }
    result = {
        "config": settings,
        "threshold": threshold,
        "rows": {
            "train": len(prepared.train.labels),
            "train_normal": int(prepared.train.labels.eq(0).sum()),
            "validation": len(validation.labels),
            "test": len(prepared.test.labels),
        },
        "validation": validation_metrics,
        "test": test_metrics,
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "preprocessor": prepared.preprocessor,
            "threshold": threshold,
            "config": settings,
        },
        models_dir / "isolation_forest.joblib",
        compress=3,
    )
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for name, figure in evaluation_figures(
        test_labels, test_scores, test_metrics["confusion_matrix"]
    ).items():
        figure.write_html(reports_dir / f"{name}.html", include_plotlyjs="directory")
    (reports_dir / "summary.md").write_text(
        "# Isolation Forest on UNSW-NB15\n\n"
        f"Normal records used for fitting: {result['rows']['train_normal']}\n\n"
        f"Threshold selected by validation anomaly F1: {threshold:.8g}\n\n"
        f"Validation F1: {validation_metrics['f1']:.4f}\n\n"
        f"Official test F1: {test_metrics['f1']:.4f}\n\n"
        f"Official test ROC-AUC: {test_metrics['roc_auc']:.4f}\n\n"
        f"Official test Average Precision: {test_metrics['average_precision']:.4f}\n",
        encoding="utf-8",
    )
    return result


def _max_samples(value: str) -> str | int | float:
    if value == "auto":
        return value
    try:
        return int(value)
    except ValueError:
        return float(value)


def _contamination(value: str) -> str | float:
    return value if value == "auto" else float(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/isolation_forest"))
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-samples", type=_max_samples, default="auto")
    parser.add_argument("--contamination", type=_contamination, default="auto")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args(argv)
    config = ExperimentConfig(
        args.n_estimators, args.max_samples, args.contamination, args.random_state
    )
    try:
        run_experiment(args.raw_dir, args.models_dir, args.reports_dir, config)
    except (OSError, ValueError) as error:
        print(f"Isolation Forest experiment failed: {error}", file=sys.stderr)
        return 1
    print(f"Saved the Isolation Forest experiment to {args.models_dir} and {args.reports_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
