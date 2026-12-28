"""``columns="RA"`` is the column RA in every reader.

It was taken apart into its letters: an error about the columns R and A, or, in a table
that has those as well, two other columns without a word.
"""

from __future__ import annotations

import pytest
import torchfits
from torchfits import data, table

VALUES = {"R": [1], "A": [2], "RA": [3]}


@pytest.fixture
def path(tmp_path):
    path = str(tmp_path / "t.fits")
    table.write(path, VALUES)
    return path


def _handle(path, columns):
    with torchfits.open_table_reader(path) as reader:
        return reader.read_torch(columns)


def _of_hdu(path, columns):
    with torchfits.open(path) as hdus:
        return hdus[1].read(columns=columns)


def _selected(path, columns):
    with torchfits.open(path) as hdus:
        return hdus[1].select(columns).read()


READERS = {
    "read": lambda path, names: torchfits.read(path, 1, columns=names),
    "read_with_header": lambda path, names: torchfits.read(
        path, 1, columns=names, return_header=True
    )[0],
    "read_rows": lambda path, names: torchfits.read(
        path, 1, columns=names, row_slice=(0, 1)
    ),
    "read_files": lambda path, names: torchfits.read([path], 1, columns=names)[0],
    "table.read": lambda path, names: table.read(path, columns=names).to_pydict(),
    "table.read_torch": lambda path, names: table.read_torch(path, columns=names),
    "shaped": lambda path, names: table.read_torch(
        path, columns=names, shape_cells=True
    ),
    "table.scan": lambda path, names: next(table.scan(path, columns=names)).to_pydict(),
    "table.scan_torch": lambda path, names: next(table.scan_torch(path, columns=names)),
    "table.reader": lambda path, names: (
        table.reader(path, columns=names).read_all().to_pydict()
    ),
    "table.scanner": lambda path, names: (
        table.scanner(path, columns=names).to_table().to_pydict()
    ),
    "open_table_reader": _handle,
    "hdu.read": _of_hdu,
    "hdu.select": _selected,
    "dataset": lambda path, names: data.FitsTableDataset(path, columns=names)[0][0],
    "lazy": lambda path, names: data.FitsTableDataset(path, columns=names, lazy=True)[
        0
    ][0],
    "stream": lambda path, names: next(
        iter(data.FitsTableIterableDataset(path, columns=names))
    ),
}


@pytest.mark.parametrize("name", READERS)
def test_a_string_is_one_column(path, name):
    read = READERS[name]
    found = read(path, "RA")
    assert list(found) == ["RA"]
    assert int(found["RA"] if hasattr(found["RA"], "dtype") else found["RA"][0]) == 3
    assert list(read(path, ["R", "RA"])) == ["R", "RA"]
    with pytest.raises(torchfits.UnknownColumnError, match="'RAR'"):
        read(path, "RAR")


def test_the_schema_and_drop_columns(path):
    assert table.schema(path, columns="RA").names == ["RA"]
    table.drop_columns(path, "RA")
    assert torchfits.read_colnames(path) == ["R", "A"]
