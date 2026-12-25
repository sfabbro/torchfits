"""Rows and columns change while readers have the file open.

A writer does not wait for them. A reader that is already open looks at the file
again before each read, because what it knew about the rows and columns would
otherwise make numbers out of the wrong bytes.
"""

from __future__ import annotations

import os
import threading
import time

import numpy as np
import pytest

import torchfits


# (reader threads, rows, pause between reads)
@pytest.mark.parametrize(
    "readers,n,pause", [(2, 200_000, 0.002), (6, 3_000_000, 0.0005)]
)
def test_delete_rows_succeeds_while_another_thread_reads(
    tmp_path, readers: int, n: int, pause: float
) -> None:
    path = str(tmp_path / "t.fits")
    torchfits.table.write(
        path,
        {"a": np.arange(n, dtype=np.float64), "b": np.arange(n, dtype=np.int32)},
        overwrite=True,
    )
    stop = threading.Event()
    reader_errors: list[BaseException] = []

    def reader() -> None:
        while not stop.is_set():
            try:
                torchfits.table.read_torch(path, mmap=False)
            except BaseException as exc:  # pragma: no cover - reported below
                reader_errors.append(exc)
            time.sleep(pause)

    threads = [threading.Thread(target=reader) for _ in range(readers)]
    for t in threads:
        t.start()
    try:
        for _ in range(15):
            torchfits.table.delete_rows(path, (0, 1))
            torchfits.table.update_rows(
                path, {"b": np.array([7], dtype=np.int32)}, row_slice=(0, 1), mmap=False
            )
    finally:
        stop.set()
        for t in threads:
            t.join()
    assert not reader_errors
    data = torchfits.table.read_torch(path)
    assert data["a"].shape[0] == n - 15
    assert float(data["a"][0]) == 15.0
    assert int(data["b"][0]) == 7


@pytest.mark.parametrize(
    "change,expected",
    [
        (lambda p: torchfits.table.delete_rows(p, (0, 1)), {"a": [1, 2], "b": [1, 2]}),
        (lambda p: torchfits.table.drop_columns(p, ["a"]), {"b": [0, 1, 2]}),
        (
            lambda p: torchfits.table.update_rows(p, {"b": [7]}, row_slice=(0, 1)),
            {"a": [0, 1, 2], "b": [7, 1, 2]},
        ),
    ],
    ids=["delete rows", "drop a column", "update a row"],
)
def test_an_open_reader_follows_changes_in_place(tmp_path, change, expected):
    path = str(tmp_path / "t.fits")
    torchfits.table.write(
        path, {"a": np.arange(3.0), "b": np.arange(3, dtype=np.int16)}
    )
    # What follows would otherwise be read as rows.
    torchfits.insert_hdu(path, np.ones((100, 100), dtype=np.float32), index=2)
    size = os.path.getsize(path)
    with torchfits.open_table_reader(path) as reader:
        change(path)
        assert os.path.getsize(path) == size
        assert {k: v.tolist() for k, v in reader.read_torch().items()} == expected
        assert reader.num_rows() == len(expected["b"])


@pytest.mark.parametrize("mmap", [True, False])
def test_a_scan_never_mixes_two_layouts_of_the_rows(tmp_path, mmap):
    path = str(tmp_path / "t.fits")
    n = 300_000
    columns = {"a": np.arange(n, dtype=np.float64), "b": np.arange(n, dtype=np.int32)}
    torchfits.table.write(path, columns)
    batches = iter(torchfits.table.scan(path, batch_size=100_000, mmap=mmap))
    next(batches)
    torchfits.table.drop_columns(path, ["a"])
    try:
        rest = [batch.to_pydict() for batch in batches]
    except RuntimeError as error:
        assert "reopen it" in str(error)
    else:
        assert rest == [
            {"b": list(range(first, first + 100_000))} for first in (100_000, 200_000)
        ]


def test_an_open_reader_keeps_a_file_that_was_replaced(tmp_path):
    path = str(tmp_path / "t.fits")
    torchfits.table.write(path, {"a": np.arange(3)})
    with torchfits.open_table_reader(path) as reader:
        torchfits.table.write(path, {"a": np.arange(5) + 10}, overwrite=True)
        assert reader.read_torch()["a"].tolist() == [0, 1, 2]
