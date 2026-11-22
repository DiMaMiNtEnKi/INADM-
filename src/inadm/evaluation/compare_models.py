"""Compare test metrics from previously saved Isolation Forest and Random Forest reports."""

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
    isolation_path: Path, random_path: Path, *, verify_isolation_reference: bool = False
) -> pd.DataFrame:
    """Compare saved test metrics with compatible split metadata."""
    isolation = _read_report(isolation_path)
    random = _read_report(random_path)
    if isolation["rows"]["test"] != random["rows"]["test"]:
        raise ValueError("The reports have different test row counts.")
    for key in ("validation_size", "split_random_state", "scale_numeric"):
        if isolation["config"][key] != random["config"][key]:
            raise ValueError(f"The reports differ in preprocessing or split setting: {key}.")

    if verify_isolation_reference and not (
        math.isclose(isolation["threshold"], ISOLATION_REFERENCE_THRESHOLD, rel_tol=1e-9)
        and math.isclose(isolation["test"]["f1"], ISOLATION_REFERENCE_F1, rel_tol=1e-9)
    ):
        raise ValueError("The saved Isolation Forest threshold or test F1 differs from the reference.")

    rows = []
    for metric in METRICS:
        isolation_value = isolation["test"][metric]
        random_value = random["test"][metric]
        for value in (isolation_value, random_value):
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Reports must contain a numeric test {metric} in [0, 1].")
        rows.append((metric, isolation_value, random_value, random_value - isolation_value))
    return pd.DataFrame(
        rows, columns=["metric", "isolation_forest", "random_forest", "random_minus_isolation"]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolation-metrics", type=Path,
                        default=Path("reports/isolation_forest/metrics.json"))
    parser.add_argument("--random-metrics", type=Path,
                        default=Path("reports/random_forest/metrics.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/model_comparison.csv"))
    parser.add_argument("--verify-isolation-reference", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.output.resolve() in (args.isolation_metrics.resolve(), args.random_metrics.resolve()):
            raise ValueError("CSV output must be separate from both input reports.")
        table = compare_reports(
            args.isolation_metrics, args.random_metrics,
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
