import csv
import hashlib

import pytest

from inadm.inference.results import result_columns
from inadm.sources.csv_source import SourceReceipt
from inadm.storage.disagreement import (
    agreement_rows, annotate_source, binary_metrics, category_rows, evaluation_rows,
    export_analytics,
)
from inadm.storage.result_index import ResultIndex

MODELS = ("isolation_forest", "random_forest", "autoencoder")
VOTES = ((0, 0, 0), (1, 0, 0), (0, 1, 1), (1, 1, 1))


def index_for(tmp_path, count):
    models = MODELS[:count]
    saved = tmp_path / "predictions.csv"
    with saved.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(result_columns(models))
        for i, bits in enumerate(VOTES, 1):
            labels = bits[:count]
            votes = sum(labels)
            agree = int(votes in (0, count))
            writer.writerow((i, *(value for label in labels for value in (0.5, label)),
                             votes, count, int(votes > count / 2), agree, 1 - agree))
    return saved, ResultIndex.build(tmp_path / "index.sqlite3", saved)


def source_for(tmp_path, text):
    path = tmp_path / "original.csv"
    path.write_bytes(text.encode("utf-8"))
    return path, SourceReceipt(str(path), hashlib.sha256(path.read_bytes()).hexdigest())


def annotations(index, receipt):
    return annotate_source(index, receipt, cancelled=lambda: False, progress=lambda _: None)


def test_ground_truth_metrics_and_zero_denominators():
    assert binary_metrics(5, 1, 2, 3) == pytest.approx(
        (5, 1, 2, 3, 8 / 11, 3 / 4, 3 / 5, 6 / 9, 1 / 6)
    )
    assert binary_metrics(4, 0, 0, 0) == (4, 0, 0, 0, 1, 0, 0, 0, 0)


@pytest.mark.parametrize("count", [1, 2, 3])
def test_agreement_pairs_and_lone_dissent(tmp_path, count):
    _, index = index_for(tmp_path, count)
    result = {(group, key): (quantity, share)
              for group, key, quantity, share in agreement_rows(index)}
    expected = 0 if count == 1 else 2
    assert result["overall", "disagreement"] == (expected, expected / 4)
    assert result["overall", "unanimous"] == (4 - expected, 1 - expected / 4)
    assert index.page(0, 10, disagreement=1)[2] == [
        row for row in index.page(0, 10)[2] if row[0] in ([2, 3] if count > 1 else [])
    ]
    if count > 1:
        assert result["pair", f"{MODELS[0]} / {MODELS[1]}"] == (2, 0.5)
    if count == 3:
        assert result["pair", f"{MODELS[1]} / {MODELS[2]}"] == (0, 0.0)
        assert result["outlier", MODELS[0]] == (2, 0.5)
        assert result["outlier", MODELS[1]] == (0, 0.0)
        assert len(index.page(0, 10, outlier=MODELS[0])[2]) == 2
    else:
        assert all(group != "outlier" for group, _ in result)


@pytest.mark.parametrize(("source", "state"), [
    ("attack_cat\nNormal\nAttack\nAttack\nNormal\n", "missing"),
    ("label,attack_cat\n0,Normal\n1,Attack\n2,Attack\n0,Normal\n", "invalid"),
])
def test_missing_or_invalid_labels_keep_categories_and_agreement(tmp_path, source, state):
    _, index = index_for(tmp_path, 3)
    _, receipt = source_for(tmp_path, source)
    assert annotations(index, receipt) == (state, True)
    assert evaluation_rows(index) == []
    assert len(category_rows(index, evaluate=False)) == 2
    assert len(agreement_rows(index)) > 3


def test_verified_original_alignment_and_analytics_exports(tmp_path):
    saved, index = index_for(tmp_path, 3)
    original, receipt = source_for(
        tmp_path, '\ufefflabel,attack_cat,description\r\n0,Normal,"a\r\nb"\r\n'
        '\r\n0,=Formula,c\r\n1,=Formula,d\r\n1,Normal,e\r\n'
    )
    assert annotations(index, receipt) == ("valid", True)
    metrics = {model: values for model, *values in evaluation_rows(index)}
    assert metrics[MODELS[0]][:4] == [1, 1, 1, 1]
    assert metrics["ensemble"][:4] == [2, 0, 0, 2]
    rows = category_rows(index, evaluate=True)
    assert ("=Formula", 2, 2, 1.0, MODELS[0], 2, 1.0) in rows
    assert ("=Formula", 2, 2, 1.0, "ensemble", 0, 0.0) in rows
    assert [row[0] for row in index.page(0, 10, category="=Formula")[2]] == [2, 3]

    options = dict(protected=(saved, original), evaluate=True, cancelled=lambda: False,
                   progress=lambda _: None)
    for kind in ("agreement", "metrics", "categories", "records"):
        output = tmp_path / f"{kind}.csv"
        count = export_analytics(index, output, kind, category="=Formula", votes=2, **options)
        assert count > 0
    with (tmp_path / "records.csv").open(newline="", encoding="utf-8") as handle:
        assert [row["row"] for row in csv.DictReader(handle)] == ["3"]
    assert "'=Formula" in (tmp_path / "categories.csv").read_text()
    original_bytes, saved_bytes = original.read_bytes(), saved.read_bytes()
    for protected in (original, saved):
        with pytest.raises(ValueError, match="separate CSV"):
            export_analytics(index, protected, "agreement", **options)
    assert (original.read_bytes(), saved.read_bytes()) == (original_bytes, saved_bytes)


def test_changed_or_missing_original_does_not_block_agreement(tmp_path):
    _, index = index_for(tmp_path, 3)
    original, receipt = source_for(tmp_path, "label\n0\n0\n1\n1\n")
    original.write_bytes(b"label\n1\n0\n1\n1\n")
    with pytest.raises(ValueError, match="changed since analysis"):
        annotations(index, receipt)
    original.unlink()
    with pytest.raises(FileNotFoundError):
        annotations(index, receipt)
    assert agreement_rows(index)[2] == ("overall", "disagreement", 2, 0.5)


def test_second_digest_check_rolls_back_annotations_if_source_changes(tmp_path, monkeypatch):
    import sqlite3

    from inadm.sources.csv_source import CsvRecords

    _, index = index_for(tmp_path, 3)
    original, receipt = source_for(tmp_path, "label\n0\n0\n1\n1\n")
    real_open = CsvRecords.open

    def replace_before_parse(records):
        original.write_bytes(b"label\n1\n0\n1\n1\n")
        return real_open(records)

    monkeypatch.setattr(CsvRecords, "open", replace_before_parse)
    with pytest.raises(ValueError, match="changed while"):
        annotations(index, receipt)
    connection = sqlite3.connect(index.path)
    try:
        assert connection.execute(
            "SELECT count(*) FROM sqlite_master WHERE name='source_annotations'"
        ).fetchone() == (0,)
    finally:
        connection.close()
    assert agreement_rows(index)[2] == ("overall", "disagreement", 2, 0.5)
