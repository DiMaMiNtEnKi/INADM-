from io import BytesIO, StringIO

import pytest
from pandas.errors import EmptyDataError, ParserError

from inadm.data import CsvSummary, load_csv, summarize_csv


def test_load_csv_reads_utf8_bytes_with_bom():
    source = BytesIO("протокол,байти\nTCP,128\n".encode("utf-8-sig"))

    csv_data = load_csv(source)

    assert csv_data.to_dict(orient="records") == [{"протокол": "TCP", "байти": 128}]


def test_summarize_csv_counts_dimensions_missing_cells_and_repeated_rows():
    source = StringIO("protocol,bytes,packets\nTCP,,\nUDP,128,2\nTCP,,\nTCP,,\n")

    summary = summarize_csv(load_csv(source))

    assert summary == CsvSummary(rows=4, columns=3, missing_values=6, duplicate_rows=2)


def test_summarize_csv_with_header_only():
    csv_data = load_csv(StringIO("protocol,bytes\n"))

    assert summarize_csv(csv_data) == CsvSummary(0, 2, 0, 0)


@pytest.mark.parametrize(
    ("contents", "error"),
    [
        ("", EmptyDataError),
        ('protocol,bytes\n"TCP,128\n', ParserError),
        ("protocol,bytes\nTCP,128,extra\n", ParserError),
    ],
)
def test_load_csv_reports_invalid_input(contents, error):
    with pytest.raises(error):
        load_csv(StringIO(contents))
