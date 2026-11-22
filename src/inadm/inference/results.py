"""Prediction CSV schema, streaming reader, and summary statistics."""

import csv
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from inadm.inference.models import MODEL_NAMES

LEGACY_COLUMNS = ("row", "anomaly_score", "prediction")
VOTE_COLUMNS = (
    "votes_for_anomaly", "model_count", "ensemble_prediction", "unanimous", "disagreement",
)


def result_columns(models: tuple[str, ...]) -> tuple[str, ...]:
    if not models or len(set(models)) != len(models) or not set(models).issubset(MODEL_NAMES):
        raise ValueError("Invalid result model selection.")
    return ("row", *(f"{model}_{kind}" for model in models for kind in ("score", "prediction")),
            *VOTE_COLUMNS)


@dataclass
class ResultStats:
    total: int
    anomalies: int
    by_model: dict[str, int]
    vote_counts: list[int]

    @classmethod
    def empty(cls, models: tuple[str, ...]):
        return cls(0, 0, dict.fromkeys(models, 0), [0] * (len(models) + 1))

    @property
    def unanimous(self) -> int:
        return self.vote_counts[0] + self.vote_counts[-1]

    @property
    def disagreement(self) -> int:
        return self.total - self.unanimous

    def add(self, row: tuple) -> None:
        votes, _, decision, _, _ = row[-5:]
        self.total += 1
        self.anomalies += decision
        self.vote_counts[votes] += 1
        for index, model in enumerate(self.by_model):
            self.by_model[model] += row[2 + index * 2]


def _model_keys(columns: tuple[str, ...], legacy_model: str | None) -> tuple[str, ...]:
    if columns == LEGACY_COLUMNS:
        return (legacy_model or "isolation_forest",)
    keys = tuple(column.removesuffix("_score") for column in columns if column.endswith("_score"))
    if columns != result_columns(keys):
        raise ValueError("Unsupported prediction CSV header.")
    return keys


@contextmanager
def read_results(path: Path, legacy_model: str | None = None):
    """Yield stored columns, selected models and validated normalized records."""
    try:
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source, strict=True)
            columns = tuple(next(reader, []))
            models = _model_keys(columns, legacy_model)

            def records() -> Iterator[tuple]:
                binary_columns = [2 + index * 2 for index in range(len(models))]
                for number, fields in enumerate(reader, 1):
                    row = tuple(
                        float(value) if index == 1 or column.endswith("_score") else int(value)
                        for index, (column, value) in enumerate(zip(columns, fields, strict=True))
                    )
                    if row[0] != number or any(row[index] not in (0, 1) for index in binary_columns):
                        raise ValueError(f"Invalid prediction record at row {number}.")
                    if any(not isfinite(row[index - 1]) for index in binary_columns):
                        raise ValueError(f"Invalid anomaly score at row {number}.")
                    if columns == LEGACY_COLUMNS:
                        label = row[2]
                        row += (label, 1, label, 1, 0)
                    else:
                        votes, count, decision, unanimous, disagreement = row[-5:]
                        agreed = votes in (0, len(models))
                        if (count != len(models) or votes != sum(row[i] for i in binary_columns)
                                or decision not in (0, 1) or unanimous != int(agreed)
                                or disagreement != 1 - unanimous):
                            raise ValueError(f"Invalid voting metadata at row {number}.")
                    yield row

            yield columns, models, records()
    except (csv.Error, UnicodeError) as error:
        raise ValueError(f"Invalid prediction CSV: {error}") from error
