"""Compare test metrics from previously saved model reports."""

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

METRICS = (
    "accuracy", "precision", "recall", "f1", "roc_auc",
    "average_precision", "false_positive_rate",
)
ISOLATION_REFERENCE_THRESHOLD = 0.429132712243484
ISOLATION_REFERENCE_F1 = 0.7694510442712926


def _read_report(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Saved metrics file not found: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return report


def compare_reports(
    isolation_path: Path, random_path: Path, *,
    autoencoder_path: Path | None = None, verify_isolation_reference: bool = False,
) -> pd.DataFrame:
    """Compare saved test metrics with compatible split metadata."""
    isolation = _read_report(isolation_path)
    random = _read_report(random_path)
    reports = {"isolation_forest": isolation, "random_forest": random}
    if autoencoder_path is not None:
        reports["autoencoder"] = _read_report(autoencoder_path)
    for report in reports.values():
        if isolation["rows"]["test"] != report["rows"]["test"]:
            raise ValueError("The reports have different test row counts.")
        for key in ("validation_size", "split_random_state", "scale_numeric"):
            if isolation["config"][key] != report["config"][key]:
                raise ValueError(f"The reports differ in preprocessing or split setting: {key}.")

    if verify_isolation_reference and not (
        math.isclose(isolation["threshold"], ISOLATION_REFERENCE_THRESHOLD, rel_tol=1e-9)
        and math.isclose(isolation["test"]["f1"], ISOLATION_REFERENCE_F1, rel_tol=1e-9)
    ):
        raise ValueError("The saved Isolation Forest threshold or test F1 differs from the reference.")

    rows = []
    for metric in METRICS:
        row = {"metric": metric}
        for name, report in reports.items():
            value = report["test"][metric]
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Reports must contain a numeric test {metric} in [0, 1].")
            row[name] = value
        row["random_minus_isolation"] = row["random_forest"] - row["isolation_forest"]
        if autoencoder_path is not None:
            row["autoencoder_minus_isolation"] = row["autoencoder"] - row["isolation_forest"]
            row["autoencoder_minus_random"] = row["autoencoder"] - row["random_forest"]
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolation-metrics", type=Path)
    parser.add_argument("--random-metrics", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--autoencoder-metrics", type=Path)
    group.add_argument("--two-models", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("reports/model_comparison.csv"))
    parser.add_argument("--verify-isolation-reference", action="store_true")
    args = parser.parse_args(argv)
    use_default_reports = args.isolation_metrics is None and args.random_metrics is None
    isolation_path = args.isolation_metrics or Path("reports/isolation_forest/metrics.json")
    random_path = args.random_metrics or Path("reports/random_forest/metrics.json")
    try:
        autoencoder_path = args.autoencoder_metrics
        default_autoencoder = Path("reports/autoencoder/metrics.json")
        if use_default_reports and autoencoder_path is None and not args.two_models:
            if default_autoencoder.exists():
                autoencoder_path = default_autoencoder
            else:
                print(f"Autoencoder report absent ({default_autoencoder}); comparing two models.")
        inputs = [isolation_path, random_path]
        if autoencoder_path is not None:
            inputs.append(autoencoder_path)
        if args.output.resolve() in {path.resolve() for path in inputs}:
            raise ValueError("CSV output must be separate from the input reports.")
        table = compare_reports(
            isolation_path, random_path,
            autoencoder_path=autoencoder_path,
            verify_isolation_reference=args.verify_isolation_reference,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.output, index=False)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Model comparison failed: {error}", file=sys.stderr)
        return 1
    print(table.to_string(index=False))
    print(f"Saved comparison to {args.output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
