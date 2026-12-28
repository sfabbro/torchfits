"""A table without ``EXTNAME`` stays without one when its file is changed or copied.

Astropy writes tables without a name. Any change that made the table anew gave it the
name "Table", which CFITSIO gives to tables in new files. A *new* file still has that
name, because readers of older files of torchfits may ask for it.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits
from torchfits import table
from torchfits.cli.main import main

fits = pytest.importorskip("astropy.io.fits")


@pytest.fixture
def path(tmp_path):
    columns = [
        fits.Column("A", "J", array=[1, 2, 3]),
        fits.Column("B", "1A", array=["a", "b", "c"]),
    ]
    path = tmp_path / "t.fits"
    fits.BinTableHDU.from_columns(columns).writeto(path)
    return str(path)


def names(path):
    with fits.open(path) as hdus:
        return [hdu.header.get("EXTNAME") for hdu in hdus]


CHANGES = {
    "insert_column": lambda path: table.insert_column(path, "C", [1, 2, 3]),
    "replace_column": lambda path: table.replace_column(path, "A", [1.5, 2, 3]),
    "rename_columns": lambda path: table.rename_columns(path, {"A": "Z"}),
    "drop_columns": lambda path: table.drop_columns(path, ["A"]),
    "append_rows": lambda path: table.append_rows(path, {"A": [1], "B": ["x"]}),
    "insert_rows": lambda path: table.insert_rows(path, {"A": [1], "B": ["x"]}, row=1),
    "delete_rows": lambda path: table.delete_rows(path, slice(0, 1)),
    "update_rows": lambda path: table.update_rows(path, {"A": [9]}, slice(0, 1)),
    "update_header": lambda path: torchfits.update_header(path, {"X": 1}, hdu=1),
    "write_checksums": lambda path: torchfits.write_checksums(path, hdu=1),
}


@pytest.mark.parametrize("name", CHANGES)
def test_a_change_makes_up_no_name(path, name):
    CHANGES[name](path)
    assert names(path) == [None, None]


@pytest.mark.parametrize("name", CHANGES)
def test_a_change_keeps_a_name(path, name):
    fits.setval(path, "EXTNAME", value="STARS", ext=1)
    CHANGES[name](path)
    assert names(path) == [None, "STARS"]


def test_an_hdu_beside_it(path):
    torchfits.insert_hdu(path, torch.ones(2, 2), index=1)
    assert names(path) == [None, None, None]


def test_copies(path, tmp_path):
    copy = str(tmp_path / "copy.fits")
    with torchfits.open(path) as hdus:
        hdus.write(copy)
        assert names(copy) == [None, None]
        whole = hdus[1].materialize()
        whole.to_fits(copy, overwrite=True)
        assert names(copy) == [None, None]
    values, header = torchfits.read(path, hdu=1, return_header=True)
    torchfits.write(copy, values, header=header, overwrite=True)
    assert names(copy) == [None, None]


def test_the_command_line(path, tmp_path):
    copy, packed, unpacked = (str(tmp_path / f"{name}.fits") for name in "cpu")
    assert main(["copy", path, copy]) == 0
    assert main(["compress", "--table", path, packed]) == 0
    assert main(["decompress", packed, unpacked]) == 0
    assert [names(name) for name in (copy, packed, unpacked)] == [[None, None]] * 3


def test_a_new_table_has_the_name_that_it_always_had(tmp_path):
    path = str(tmp_path / "new.fits")
    for write in (torchfits.write, table.write):
        write(path, {"A": np.arange(3)}, overwrite=True)
        assert names(path) == [None, "Table"]
        write(path, {"A": np.arange(3)}, header={"X": 1}, overwrite=True)
        assert names(path) == [None, "Table"]
