"""``TSCAL = 1`` and ``TZERO = 0`` change no number, also beside a ``TNULL``.

Such a column of integers became float64 with NaN for the missing cells, except one
of 64 bits. The tables of housekeeping data of Swift and NuSTAR are full of them.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits
from torchfits import table

NULL = 2


@pytest.fixture(
    params=[
        ("B", {"bscale": 1.0, "bzero": 0.0}),
        ("I", {"bscale": 1.0, "bzero": 0.0}),
        ("J", {"bscale": 1.0, "bzero": 0.0}),
        ("K", {"bscale": 1.0, "bzero": 0.0}),
        ("J", {"bzero": 0.0}),
        ("B", {"bscale": 1.0}),
        ("3J", {"bscale": 1.0}),
    ],
    ids=lambda param: "-".join([param[0], *param[1]]),
)
def written(request, tmp_path):
    """A file with such a column, and what it has."""
    code, scale = request.param
    values = np.arange(6, dtype={"B": "u1", "I": "i2", "J": "i4", "K": "i8"}[code[-1]])
    if code == "3J":
        values = values.reshape(2, 3)
    path = str(tmp_path / "scaled.fits")
    spec = {"format": code, "tnull": NULL, **scale}
    table.write(path, {"S": values}, schema={"S": spec})
    return path, values


def test_every_reader_gives_integers(written):
    path, values = written
    want = torch.from_numpy(values)
    with torchfits.open(path) as hdul:
        cards = hdul[1].header
        assert "TNULL1" in cards and ("TSCAL1" in cards or "TZERO1" in cards)
        got = [hdul[1].read()["S"], hdul[1].data["S"]]
    got += [torchfits.read(path, hdu=1)["S"], table.read_torch(path)["S"]]
    for column in got:
        assert column.dtype == want.dtype
        assert torch.equal(column.reshape(want.shape), want)


def test_the_missing_cells_are_null_in_arrow(written):
    path, values = written
    pa = pytest.importorskip("pyarrow")
    column = table.read(path).column("S")
    assert table.schema(path).field("S").type == column.type
    inner = column.type if values.ndim == 1 else column.type.value_type
    assert inner == pa.from_numpy_dtype(values.dtype)
    want = np.where(values == NULL, None, values.astype(object)).tolist()
    assert column.to_pylist() == want


def test_other_libraries_give_the_same(written):
    path, values = written
    fits = pytest.importorskip("astropy.io.fits")
    fitsio = pytest.importorskip("fitsio")
    for other in (fits.getdata(path, 1)["S"], fitsio.read(path, ext=1)["S"]):
        assert other.dtype.newbyteorder("=") == values.dtype
        assert np.array_equal(other, values)


def test_where_leaves_the_missing_cells_out(written):
    path, values = written
    if values.ndim > 1:
        pytest.skip("one cell for each row")
    rows = table.read_torch(path, where="S IS NOT NULL")["S"]
    assert rows.tolist() == [0, 1, 3, 4, 5] and not rows.is_floating_point()


def test_a_real_scale_still_gives_floats(tmp_path):
    path = str(tmp_path / "scaled.fits")
    spec = {"format": "J", "bscale": 0.5, "bzero": 0.0, "tnull": NULL}
    table.write(path, {"S": np.arange(4, dtype="i4")}, schema={"S": spec})
    column = table.read_torch(path)["S"]
    assert column.dtype == torch.float64
    assert torch.isnan(column).tolist() == [False, False, True, False]
    assert column[[0, 1, 3]].tolist() == [0.0, 0.5, 1.5]
