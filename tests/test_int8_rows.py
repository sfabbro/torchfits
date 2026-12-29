"""Rows of int8 numbers for a column of another type.

``append_rows``, ``insert_rows`` and ``update_rows`` stored their bytes as unsigned
numbers, so that -1 became 255. Only a column of unsigned bytes with ``TZERO = -128``,
and cells of any length, had the right ones.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits
from torchfits import table

ROWS = np.array([[-1, 5], [-128, 0], [127, -2]], "i1")


def append(path, rows):
    table.append_rows(path, {"v": rows})
    return slice(3, 6)


def insert(path, rows):
    table.insert_rows(path, {"v": rows}, row=1)
    return slice(1, 4)


def update(path, rows):
    table.update_rows(path, {"v": rows}, slice(0, 3))
    return slice(0, 3)


@pytest.mark.parametrize("change", [append, insert, update])
@pytest.mark.parametrize("form", [np.array, torch.tensor, np.asfortranarray])
@pytest.mark.parametrize("dtype", ["i1", "i2", "i4", "i8", "f4", "f8", "c8"])
def test_vectors(tmp_path, change, form, dtype):
    path = str(tmp_path / "table.fits")
    table.write(path, {"v": np.full((3, 2), 100, dtype)})
    where = change(path, form(ROWS))
    got = torchfits.read(path, hdu=1)["v"].numpy()
    assert got[where].tolist() == ROWS.tolist()
    assert len(got) == 3 or sorted(got.sum(1).real)[-3:] == [200] * 3


@pytest.mark.parametrize("change", [append, insert, update])
@pytest.mark.parametrize("dtype", ["i1", "i2", "i4", "i8", "f4", "f8", "u2"])
def test_ascii_tables(tmp_path, change, dtype):
    path = str(tmp_path / "table.fits")
    table.write(path, {"v": np.full(3, 100, dtype)}, table_type="ascii")
    where = change(path, ROWS[:, 0])
    got = table.read(path)["v"].to_pylist()
    assert got[where] == (ROWS[:, 0]).tolist()


@pytest.mark.parametrize("change", [append, insert, update])
@pytest.mark.parametrize("dtype", ["u1", "u2", "u4", "u8"])
def test_an_unsigned_column_refuses_negative_ones(tmp_path, change, dtype):
    path = str(tmp_path / "table.fits")
    table.write(path, {"v": np.full(3, 100, dtype)})
    before = open(path, "rb").read()
    with pytest.raises(ValueError, match="nothing was written"):
        change(path, ROWS[:, 0])
    assert open(path, "rb").read() == before
    where = change(path, np.array([1, 0, 127], "i1"))
    assert table.read(path)["v"].to_pylist()[where] == [1, 0, 127]
