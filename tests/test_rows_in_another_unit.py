"""Edits of a table with astropy values in another unit than the column's.

``append_rows`` put 5000 m/s into a column in km/s as 5000.
"""

import numpy as np
import pytest

from torchfits import table

units = pytest.importorskip("astropy.units")
QTable = pytest.importorskip("astropy.table").QTable
Column = pytest.importorskip("astropy.table").Column


@pytest.fixture
def path(tmp_path):
    path = str(tmp_path / "speeds.fits")
    schema = {"v": {"unit": "km/s"}, "w": {"unit": "furlongs per moon"}}
    data = {name: np.arange(2.0) for name in ("v", "w", "x")}
    table.write(path, data, schema=schema)
    return path


EDITS = {
    "append_rows": lambda p, rows: table.append_rows(p, rows),
    "append_rows QTable": lambda p, rows: table.append_rows(p, QTable(rows)),
    "insert_rows": lambda p, rows: table.insert_rows(p, rows, row=2),
    "update_rows": lambda p, rows: table.update_rows(p, rows, slice(0, 2)),
}


@pytest.mark.parametrize("edit", EDITS.values(), ids=EDITS)
def test_another_unit_is_refused_and_the_same_is_stored(path, edit):
    before = open(path, "rb").read()
    speeds = np.array([5000.0, 6000.0]) * units.m / units.s
    for values in (speeds, Column([1.0, 2.0], unit="s")):
        with pytest.raises(ValueError, match="has this column in km/s"):
            edit(path, {"v": values})
    assert open(path, "rb").read() == before
    edit(path, {"v": speeds.to("km/s")})
    assert table.read(path)["v"].to_pylist()[-2:] == [5.0, 6.0]


def test_a_column_without_a_unit_takes_any(path):
    table.append_rows(path, {"x": [7.0] * units.m})
    assert table.read(path)["x"].to_pylist()[-1] == 7.0
    # Nobody can compare a unit that means nothing.
    with pytest.raises(ValueError, match="in furlongs per moon"):
        table.append_rows(path, {"w": [7.0] * units.m})
    table.append_rows(path, {"w": [7.0]})
    assert table.read(path)["w"].to_pylist()[-1] == 7.0


@pytest.mark.parametrize("unit", [{"unit": "m"}, {}], ids=str)
def test_replace_column_with_a_new_unit(path, unit):
    table.replace_column(path, "v", [5.0, 6.0] * units.m, **unit)
    assert table.read(path)["v"].to_pylist() == [5.0, 6.0]
    field = table.schema(path, include_fits_metadata=True).field("v")
    assert field.metadata[b"fits_tunit"] == b"m"
