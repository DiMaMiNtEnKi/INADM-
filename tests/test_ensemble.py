import csv
import itertools
import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from inadm.inference.analysis import AnalysisCancelled, analyze_ensemble
from inadm.inference.ensemble import STRATEGIES, vote
from inadm.inference.export import EXPORT_FILTERS, export_count, export_filtered
from inadm.inference.models import MODEL_NAMES, PredictionBatch
from inadm.inference.results import read_results
from inadm.sources import CsvSource
from inadm.storage.history import AnalysisMetadata, HistoryStore
from inadm.storage.result_index import ResultIndex

COMBINATIONS = [
    models for count in range(1, 4) for models in itertools.combinations(MODEL_NAMES, count)
]


class FixedPredictor:
    def __init__(self, offset):
        self.offset = offset
        self.calls = []

    def predict(self, frame, *, batch_size):
        ids = frame["id"].astype(int).to_numpy()
        self.calls.append(ids.tolist())
        binary = (ids >> self.offset) & 1
        return PredictionBatch(ids / (self.offset + 1), binary)


def analyze(source, models, destination, *, strategy="majority", cancelled=lambda: False):
    predictors = {key: FixedPredictor(tuple(MODEL_NAMES).index(key)) for key in models}
    result = analyze_ensemble(
        source, predictors, destination, strategy=strategy, batch_size=3,
        cancelled=cancelled, progress=lambda _: None,
    )
    return result, predictors


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


@pytest.mark.parametrize("models", COMBINATIONS)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_all_model_combinations_strategies_and_export_filters(tmp_path, models, strategy):
    def batches(size):
        calls.append(size)
        for rows in ([0, 1, 2], [3, 4, 5], [6, 7]):
            yield pd.DataFrame({"id": rows})

    class Source:
        def batches(self, size):
            return batches(size)

    calls = []
    result, predictors = analyze(Source(), models, tmp_path / "predictions.csv", strategy=strategy)
    assert calls == [3]
    for predictor in predictors.values():
        assert predictor.calls == [[0, 1, 2], [3, 4, 5], [6, 7]]
    rows = csv_rows(result.path)
    count = len(models)
    expected = {mode: [] for mode in EXPORT_FILTERS}
    model_predictions = {model: [] for model in models}
    for original_id, row in enumerate(rows):
        individual = [(original_id >> tuple(MODEL_NAMES).index(model)) & 1 for model in models]
        votes = sum(individual)
        decision = int({"or": votes >= 1, "majority": votes > count / 2, "and": votes == count}[strategy])
        agreed = votes in (0, count)
        assert int(row["row"]) == original_id + 1
        assert int(row["votes_for_anomaly"]) == votes
        assert int(row["ensemble_prediction"]) == decision
        assert int(row["model_count"]) == count
        assert int(row["unanimous"]) == agreed
        assert int(row["disagreement"]) == (not agreed)
        for model, prediction in zip(models, individual):
            assert int(row[f"{model}_prediction"]) == prediction
            model_predictions[model].append(prediction)
        flags = (True, decision == 1, decision == 0, agreed, not agreed, votes == count, votes == 0)
        for mode, match in zip(EXPORT_FILTERS, flags):
            if match:
                expected[mode].append(row)

    assert len(rows) == result.stats.total == 8
    assert result.stats.by_model == {key: sum(values) for key, values in model_predictions.items()}
    for mode, subset in expected.items():
        export = tmp_path / f"{mode}.csv"
        assert export_filtered(result.path, export, mode=mode, batch_size=2) == len(subset)
        assert export_count(result.stats, mode) == len(subset)
        assert csv_rows(export) == subset
        assert export.read_text().splitlines()[0] == result.path.read_text().splitlines()[0]


def test_empty_model_selection_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="one, two, or three"):
        vote(np.empty((2, 0)))
    with pytest.raises(ValueError, match="Invalid result model selection"):
        analyze(CsvSource(tmp_path / "missing.csv"), (), tmp_path / "result.csv")


def test_original_export_alignment_formula_protection_and_changed_source(tmp_path):
    original = tmp_path / "traffic.csv"
    original.write_bytes(
        '\ufeffid,proto,service,label,attack_cat,row\r\n'
        '1,tcp,"line\r\nbreak",0,@text,=1+2\r\n'
        '\r\n0,tcp,http,0,normal, -SUM(A1)\r\n'
        '3,udp,http,1,attack,\t=3\r\n'
        '2,tcp,http,0,normal,-12.5\r\n'.encode("utf-8")
    )
    before = original.read_bytes()
    source = CsvSource(original)
    result, predictors = analyze(source, ("isolation_forest",), tmp_path / "result.csv")
    assert source.receipt is not None
    destination = tmp_path / "export.csv"
    progress = []
    assert export_filtered(
        result.path, destination, include_features=True, mode="anomaly", receipt=source.receipt,
        batch_size=2, progress=progress.append,
    ) == 2
    assert progress[-1] == 4
    exported = csv_rows(destination)
    assert [item["row"] for item in exported] == ["1", "3"]
    assert [item["metadata__id"] for item in exported] == ["1", "3"]
    assert exported[0]["feature__service"] == "line\r\nbreak"
    assert exported[0]["metadata__attack_cat"] == "'@text"
    assert exported[0]["feature__row"] == "'=1+2"
    assert exported[1]["feature__row"] == "'\t=3"
    assert original.read_bytes() == before

    export_filtered(
        result.path, destination, include_features=True, mode="normal", receipt=source.receipt
    )
    assert [item["feature__row"] for item in csv_rows(destination)] == ["' -SUM(A1)", "-12.5"]
    saved = destination.read_bytes()
    original.write_bytes(before.replace(b"http", b"dns!"))
    with pytest.raises(ValueError, match="changed since analysis"):
        export_filtered(result.path, destination, include_features=True, receipt=source.receipt)
    original.unlink()
    with pytest.raises(ValueError, match="unavailable"):
        export_filtered(result.path, destination, include_features=True, receipt=source.receipt)
    assert destination.read_bytes() == saved
    assert export_filtered(result.path, destination, receipt=source.receipt) == 4
    assert "feature__row" not in csv_rows(destination)[0]
    assert predictors["isolation_forest"].calls == [[1, 0, 3], [2]]


def test_large_export_is_streamed_and_cancelled_without_replacing_output(tmp_path):
    original = tmp_path / "traffic.csv"
    with original.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(["id", "proto"])
        writer.writerows((number, "tcp") for number in range(3072))
    source = CsvSource(original)
    result = analyze_ensemble(
        source, {"isolation_forest": FixedPredictor(0)}, tmp_path / "result.csv",
        batch_size=128, progress=lambda _: None, cancelled=lambda: False,
    )
    output = tmp_path / "export.csv"
    output.write_text("previous", encoding="utf-8")
    progress = []
    with pytest.raises(AnalysisCancelled):
        export_filtered(
            result.path, output, include_features=True, receipt=source.receipt, batch_size=17,
            progress=progress.append, cancelled=lambda: bool(progress),
        )
    assert progress == [17]
    assert output.read_text(encoding="utf-8") == "previous"
    assert export_filtered(
        result.path, output, include_features=True, receipt=source.receipt, batch_size=17,
    ) == 3072
    assert len(csv_rows(output)) == 3072


def test_migrate_legacy_history_and_reexport_after_reopen(tmp_path):
    legacy = tmp_path / "old.csv"
    legacy.write_text("row,anomaly_score,prediction\n1,0.7,1\n2,0.2,0\n", encoding="utf-8")
    history = tmp_path / "history.db"
    with sqlite3.connect(history) as connection:
        connection.execute(
            "CREATE TABLE analyses (id INTEGER PRIMARY KEY, timestamp TEXT, filename TEXT, "
            "model TEXT, total INTEGER, anomalies INTEGER, result_path TEXT)"
        )
        connection.execute(
            "INSERT INTO analyses VALUES (1,'2026-01-01T12:00:00+00:00','old.csv',"
            "'random_forest',2,1,?)", (str(legacy),),
        )
    connection.close()
    store = HistoryStore(history)
    old, = store.entries()
    assert old.metadata is None
    assert old.models == ("random_forest",)
    assert old.disagreement == 0
    output = tmp_path / "legacy_export.csv"
    assert export_filtered(legacy, output, mode="unanimous", legacy_model=old.model) == 2
    assert output.read_text() == legacy.read_text()
    assert export_filtered(legacy, output, mode="disagreement", legacy_model=old.model) == 0
    assert output.read_text() == "row,anomaly_score,prediction\n"

    original = tmp_path / "traffic.csv"
    original.write_text("id,proto\n0,tcp\n1,udp\n3,tcp\n", encoding="utf-8")
    source = CsvSource(original)
    new, _ = analyze(source, ("random_forest", "autoencoder"), tmp_path / "result.csv")
    entry = store.record(
        original.name, "random_forest", new.stats.total, new.stats.anomalies, new.path,
        metadata=AnalysisMetadata(("random_forest", "autoencoder"), "majority", new.stats, source.receipt),
    )
    saved, prior = HistoryStore(history).entries()
    assert saved == entry and prior == old
    assert saved.disagreement == 1
    assert export_filtered(
        Path(saved.result_path), output, mode="disagreement",
        include_features=True, receipt=saved.metadata.source,
    ) == 1
    assert csv_rows(output)[0]["metadata__id"] == "3"


def test_disk_index_filters_search_and_sorts_across_pages(tmp_path):
    source = tmp_path / "traffic.csv"
    source.write_text("id\n" + "".join(f"{index}\n" for index in range(8)), encoding="utf-8")
    result, _ = analyze(
        CsvSource(source), ("isolation_forest", "random_forest"), tmp_path / "result.csv"
    )
    index = ResultIndex.build(tmp_path / "preview.sqlite3", result.path)
    assert index.stats == result.stats
    page, pages, rows = index.page(1, 3, sort=1, descending=True)
    assert (page, pages) == (1, 3)
    assert [row[0] for row in rows] == [5, 4, 3]
    page, pages, rows = index.page(0, 1, decision=1, votes=2)
    assert (page, pages) == (0, 2)
    assert rows[0][0] == 4
    assert index.page(0, 1, row=8)[2][0][0] == 8
    assert not index.page(0, 1, row=8, decision=0)[2]
    with read_results(result.path) as (_, _, rows):
        assert len(list(rows)) == 8


def test_export_distinguishes_csv_modified_during_read(tmp_path):
    original = tmp_path / "traffic.csv"
    original.write_bytes(b"id,proto\n0,tcp\n1,udp\n")
    source = CsvSource(original)
    result, _ = analyze(source, ("isolation_forest",), tmp_path / "result.csv")
    output = tmp_path / "export.csv"
    output.write_bytes(b"previous")
    before = original.stat()

    def modify_after_first_row(rows):
        if rows == 1:
            with original.open("r+b") as stream:
                stream.seek(-4, os.SEEK_END)
                stream.write(b"dns")
            os.utime(original, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))

    with pytest.raises(ValueError, match="changed while it was being read"):
        export_filtered(
            result.path, output, include_features=True, receipt=source.receipt,
            batch_size=1, progress=modify_after_first_row,
        )
    assert output.read_bytes() == b"previous"
    assert original.stat().st_size == before.st_size
