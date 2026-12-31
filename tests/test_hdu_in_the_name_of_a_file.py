"""Functions for tables and an HDU in the name of the file, ``cat.fits[T2]``.

They took ``hdu=``, HDU 1 by default, whatever the name said: a read gave the
rows of another table, and ``delete_rows("cat.fits[T2]", 0)`` deleted one of it.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import torchfits
from torchfits import table
from torchfits.data import FitsTableDataset, FitsTableIterableDataset


@pytest.fixture
def path(tmp_path):
    path = str(tmp_path / "cat.fits")
    for number, name in enumerate(["T1", "T2", "T3"], 1):
        part = {"n": np.arange(number * 2, dtype="i4")}
        hdu = torchfits.TableHDU(part, header={"EXTNAME": name})
        if number == 1:
            torchfits.HDUList([torchfits.TensorHDU(None), hdu]).write(path)
        else:
            torchfits.insert_hdu(path, part, number, header={"EXTNAME": name})
    assert [table.read(path, hdu=i).num_rows for i in (1, 2, 3)] == [2, 4, 6]
    return path


ROW = {"n": np.array([7], "i4")}
READS = {
    "read": lambda p, **k: table.read(p, **k).num_rows,
    "read_torch": lambda p, **k: len(table.read_torch(p, **k)["n"]),
    "scan": lambda p, **k: sum(b.num_rows for b in table.scan(p, **k)),
    "scan_torch": lambda p, **k: sum(len(b["n"]) for b in table.scan_torch(p, **k)),
    "reader": lambda p, **k: table.reader(p, **k).read_all().num_rows,
    "read_nrows": lambda p, **k: torchfits.read_nrows(p, **k),
    "FitsTableDataset": lambda p, **k: len(FitsTableDataset(p, **k)),
    "FitsTableIterableDataset": lambda p, **k: sum(
        1 for _ in FitsTableIterableDataset(p, **k)
    ),
}
EDITS = {
    "append_rows": lambda p, **k: table.append_rows(p, ROW, **k),
    "insert_rows": lambda p, **k: table.insert_rows(p, ROW, row=0, **k),
    "update_rows": lambda p, **k: table.update_rows(p, ROW, slice(0, 1), **k),
    "delete_rows": lambda p, **k: table.delete_rows(p, 0, **k),
    "rename_columns": lambda p, **k: table.rename_columns(p, {"n": "m"}, **k),
    "insert_column": lambda p, **k: table.insert_column(p, "z", np.arange(4), **k),
}


@pytest.mark.parametrize("read", READS.values(), ids=READS)
def test_a_read_takes_the_hdu_of_the_name(path, read):
    for name in ("[T2]", "[2]", "[t2,1]"):
        for other in ("T1", 3):
            with pytest.raises(ValueError):
                read(path + name, hdu=other)
        assert read(path + name) == read(path + name, hdu=2) == 4
        assert read(path + name, hdu="T2") == 4
    assert read(path + "[1]") == read(path + "[T1]") == 2


@pytest.mark.parametrize("edit", EDITS.values(), ids=EDITS)
def test_an_edit_takes_the_hdu_of_the_name(path, edit):
    before = open(path, "rb").read()
    for name in ("[T2]", "[2]"):
        with pytest.raises(ValueError):
            edit(path + name, hdu=3)
    assert open(path, "rb").read() == before
    others = [table.read(path, hdu=i).to_pydict() for i in (1, 3)]
    edit(path + "[T2]")
    assert open(path, "rb").read() != before
    assert [table.read(path, hdu=i).to_pydict() for i in (1, 3)] == others


def test_a_name_that_no_hdu_has_is_an_error(path):
    with pytest.raises((OSError, RuntimeError)):
        table.read(path + "[NOPE]")


def test_threads_wait_for_each_other_under_any_name_of_the_file(path):
    names = [path, path + "[1]", path + "[T1]", " " + path]

    def append(name):
        for _ in range(25):
            table.append_rows(name, ROW)

    with ThreadPoolExecutor(len(names)) as pool:
        list(pool.map(append, names))
    assert table.read(path, hdu=1).num_rows == 2 + 25 * len(names)
    assert table.read(path, hdu=3).num_rows == 6
