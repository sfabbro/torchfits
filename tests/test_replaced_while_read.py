"""A file that another program replaces while threads read tables from it by name.

Every read has to return one of the files as a whole: never the header of one
with the rows of another.
"""

import os
import threading

import pytest
import torch

import torchfits

N_VERSIONS = 4


def _version(path, v):
    """A table of which every cell and the number of rows say which version it is."""
    n = 40 + 25 * v
    columns = {"pad": torch.zeros((n, 3), dtype=torch.int16)} if v % 2 else {}
    columns["a"] = torch.full((n,), v, dtype=torch.int32)
    columns["b"] = torch.full((n,), float(v), dtype=torch.float64)
    columns["cells"] = [
        torch.full((1 + i % 5,), v, dtype=torch.int32) for i in range(n)
    ]
    torchfits.table.write(path, columns, overwrite=True)


def _check(read):
    v = int(read["a"][0])
    n = 40 + 25 * v
    assert read["a"].tolist() == [v] * n
    assert read["b"].tolist() == [v] * n
    if "cells" in read:
        assert set(torch.cat(read["cells"]).tolist()) == {v}


READS = {
    "rows": lambda path: torchfits.table.read_torch(path, hdu=1, columns=["a", "b"]),
    "where": lambda path: torchfits.table.read_torch(
        path, hdu=1, columns=["a", "b"], where="a >= 0"
    ),
    "cells": lambda path: torchfits.table.read_torch(path, hdu=1),
}


@pytest.mark.parametrize("read", READS.values(), ids=READS.keys())
def test_a_read_returns_one_file(tmp_path, read):
    versions = [str(tmp_path / f"{v}.fits") for v in range(N_VERSIONS)]
    for v, path in enumerate(versions):
        _version(path, v)
    path = str(tmp_path / "table.fits")
    os.link(versions[0], path)
    stop = threading.Event()
    failures = []

    def replace():
        v = 0
        while not stop.is_set():
            v = (v + 1) % N_VERSIONS
            os.link(versions[v], path + ".new")
            os.replace(path + ".new", path)

    def loop():
        try:
            while not stop.is_set():
                _check(read(path))
        except Exception as error:
            failures.append(error)
            stop.set()

    threads = [threading.Thread(target=run) for run in (replace, loop, loop)]
    for thread in threads:
        thread.start()
    stop.wait(timeout=1.0)
    stop.set()
    for thread in threads:
        thread.join()
    assert not failures, failures[0]


@pytest.mark.parametrize("where", [None, "a >= 0", "a >= 0 OR b >= 0"])
@pytest.mark.parametrize("scan", ["scan", "scan_torch"])
def test_a_scan_stays_with_its_file(tmp_path, scan, where):
    path = str(tmp_path / "table.fits")
    _version(path, 1)
    _version(path + ".new", 3)
    batches = getattr(torchfits.table, scan)(
        path, hdu=1, columns=["a"], batch_size=10, where=where
    )
    seen = [next(batches)]
    os.replace(path + ".new", path)
    seen += batches
    values = [int(value) for batch in seen for value in batch["a"]]
    assert values == [1] * 65


def test_an_open_file_counts_its_own_hdus(tmp_path):
    path = tmp_path / "table.fits"
    _version(str(path), 0)
    file = torchfits._C.open_fits_file(str(path), "r")
    # The new file goes on where the open one ends.
    one = path.read_bytes()
    longer = tmp_path / "longer.fits"
    longer.write_bytes(one + one[2880:])
    os.replace(longer, path)
    assert file.get_num_hdus() == 2
    file.close()
    assert torchfits._C.read_num_hdus(str(path)) == 3
