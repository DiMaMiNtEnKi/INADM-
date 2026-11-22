import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from inadm.sources import CsvSource
from inadm.sources.csv_source import CsvRecords


def test_unchanged_csv_with_windows_path_stat_semantics(tmp_path, monkeypatch):
    path = tmp_path / "source.csv"
    data = b'\xef\xbb\xbfid,service\r\n1,"first\r\nsecond"\r\n2,http\r\n'
    path.write_bytes(data)

    # Simulate the legacy Windows path API returning creation time in st_ctime.
    # The open handle still supplies NT change time.
    real_stat = Path.stat

    def path_stat(self, **kwargs):
        result = real_stat(self, **kwargs)
        if self != path:
            return result
        return SimpleNamespace(
            st_dev=result.st_dev, st_ino=result.st_ino, st_size=result.st_size,
            st_mtime_ns=result.st_mtime_ns, st_ctime_ns=result.st_ctime_ns - 1_000_000,
        )

    monkeypatch.setattr(Path, "stat", path_stat)
    source = CsvSource(path)
    chunks = list(source.batches(1))
    assert [frame.iloc[0]["service"] for frame in chunks] == ["first\r\nsecond", "http"]
    assert source.receipt.sha256 == hashlib.sha256(data).hexdigest()


def test_csv_source_reads_large_csv_in_bounded_batches(tmp_path):
    path = tmp_path / "long.csv"
    data = b"id,proto\r\n" + b"".join(f"{index},tcp\r\n".encode() for index in range(4099))
    path.write_bytes(data)
    source = CsvSource(path)
    lengths = []
    for batch in source.batches(128):
        first = sum(lengths)
        lengths.append(len(batch))
        assert batch["id"].astype(int).tolist() == list(range(first, first + len(batch)))
    assert lengths == [128] * 32 + [3]
    assert source.receipt.sha256 == hashlib.sha256(data).hexdigest()


def test_same_size_modification_during_read_is_rejected(tmp_path):
    path = tmp_path / "source.csv"
    path.write_bytes(b"id,proto\n0,tcp\n1,udp\n")
    before = path.stat()
    records = CsvRecords(path)
    with records.open() as (_, rows):
        assert next(rows) == ["0", "tcp"]
        with path.open("r+b") as source:
            source.seek(-4, os.SEEK_END)
            source.write(b"dns")
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
        assert path.stat().st_size == before.st_size
        with pytest.raises(ValueError, match="changed while it was being read"):
            list(rows)
    assert records.receipt is None


def test_replacement_during_read_is_rejected_even_with_same_bytes(tmp_path):
    path = tmp_path / "source.csv"
    data = b"id,proto\n0,tcp\n1,udp\n"
    path.write_bytes(data)
    replacement = tmp_path / "replacement.csv"
    replacement.write_bytes(data)
    before = path.stat()
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    records = CsvRecords(path)
    with records.open() as (_, rows):
        assert next(rows) == ["0", "tcp"]
        try:
            replacement.replace(path)
        except PermissionError:
            if os.name == "nt":
                pytest.skip("Windows denied replacing an open file with this sharing mode.")
            raise
        with pytest.raises(ValueError, match="changed while it was being read"):
            list(rows)
    assert records.receipt is None


def test_reopening_source_name_checks_file_identity(tmp_path, monkeypatch):
    path = tmp_path / "source.csv"
    path.write_bytes(b"id,proto\n0,tcp\n")
    real_fstat = os.fstat
    calls = 0

    def fstat(fd):
        nonlocal calls
        calls += 1
        stat = real_fstat(fd)
        if calls < 3:
            return stat
        return SimpleNamespace(
            st_dev=stat.st_dev, st_ino=stat.st_ino + 1, st_size=stat.st_size,
            st_mtime_ns=stat.st_mtime_ns, st_ctime_ns=stat.st_ctime_ns,
        )

    monkeypatch.setattr(os, "fstat", fstat)
    with pytest.raises(ValueError, match="changed while it was being read"):
        list(CsvSource(path).batches(1))
