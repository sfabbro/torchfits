"""Integers in columns whose format names another type of number.

Numbers of int8, uint16, uint32 and uint64 are stored less an offset, but only as
integers: as floating point numbers they would lose their last digits. Whatever the
format, the numbers come back, or a function refuses them and changes nothing.
"""

from __future__ import annotations

import numpy as np
import pytest

import torchfits
from torchfits import table

TYPES = ["int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"]


def flat(column):
    """The numbers of a column, one after the other."""
    found = []
    for cell in column.to_pylist():
        found += cell if isinstance(cell, list) else [cell]
    return found


def in_batches(path, value, schema):
    with table.writer(path, schema=schema, overwrite=True) as out:
        out.write({"v": value[:1]})
        out.write({"v": value[1:]})


def in_a_new_column(path, value, schema):
    table.write(path, {"w": np.arange(len(value))}, overwrite=True)
    table.insert_column(path, "v", value, **schema["v"])


def in_another_column(path, value, schema):
    table.write(path, {"v": np.arange(len(value))}, overwrite=True)
    table.replace_column(path, "v", value, **schema["v"])


def with_the_old_header(path, value, schema):
    """As a program does that reads a table, and changes the format of a column."""
    table.write(path, {"v": value}, overwrite=True)
    header = torchfits.read_header(path, hdu=1)
    table.write(path, {"v": value}, header=header, schema=schema, overwrite=True)


def in_a_table(path, value, schema):
    table.write(path, {"v": value}, schema=schema, overwrite=True)


@pytest.mark.parametrize("shape", ["numbers", "vectors", "lists", "slices"])
@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize(
    "write",
    [in_a_table, in_batches, in_a_new_column, in_another_column, with_the_old_header],
)
def test_the_numbers_come_back(tmp_path, dtype, write, shape):
    path = str(tmp_path / "table.fits")
    limits = np.iinfo(dtype)
    rows = [[100, 3], [1, limits.max], [limits.min, 0]]
    for code in "BIJKED":
        value = np.array(rows, dtype)
        repeat = "2"
        if shape == "numbers":
            value, repeat = value.reshape(-1), ""
        elif shape == "lists":
            value, repeat = [*value, np.array([7], dtype)], "1P"
        elif shape == "slices":
            value, repeat = value[:, ::-1], "2"
        numbers = np.concatenate([np.ravel(cell) for cell in value])
        wanted = numbers.tolist()
        try:
            write(path, value, {"v": {"format": f"{repeat}{code}"}})
        except ValueError:
            stored = {"B": "uint8", "I": "int16", "J": "int32", "K": "int64"}
            its_own = {"int8": "B", "uint16": "I", "uint32": "J", "uint64": "K"}
            assert code not in "ED", (code, "must take every integer")
            assert its_own.get(dtype) != code, code
            range_ = np.iinfo(stored[code])
            fits = limits.min >= range_.min and limits.max <= range_.max
            assert not fits, (code, "holds every number of this type")
            continue
        if code in "ED":
            wanted = numbers.astype("f4" if code == "E" else "f8").tolist()
        assert flat(table.read(path)["v"]) == wanted, code
        if code in "ED":
            assert "TZERO1" not in torchfits.read_header(path, hdu=1), code


def test_an_offset_of_the_caller(tmp_path):
    """An offset is taken with a floating point format if no digit is lost."""
    path = str(tmp_path / "table.fits")
    small = np.array([0, 3, 2**32 - 1], "u4")

    def write(value, code, zero):
        schema = {"v": {"format": code, "bzero": zero}}
        table.write(path, {"v": value}, schema=schema, overwrite=True)

    write(small, "D", 2**31)
    assert torchfits.read_header(path, hdu=1)["TZERO1"] == 2**31
    assert table.read(path)["v"].to_pylist() == [0, 3, 2**32 - 1]
    write([small, small[:1]], "1PD", 2**31)
    assert table.read(path)["v"].to_pylist() == [[0, 3, 2**32 - 1], [0]]
    before = open(path, "rb").read()
    for value, code, zero in (
        (small, "E", 2**31),
        (np.array([0, 3], "u8"), "D", 2**63),
        ([np.array([0, 3], "u8"), np.array([1], "u8")], "1PD", 2**63),
    ):
        with pytest.raises(ValueError, match="leave out bzero"):
            write(value, code, zero)
    with pytest.raises(ValueError, match="needs an integer TFORM"):
        write(small, "D", 5)
    assert open(path, "rb").read() == before


def test_missing_numbers(tmp_path):
    path = str(tmp_path / "table.fits")
    value = np.ma.MaskedArray(np.array([3, 9, 2**64 - 1], "u8"), mask=[0, 1, 0])
    table.write(path, {"v": value}, schema={"v": {"format": "D"}}, overwrite=True)
    got = table.read(path)["v"].to_numpy()
    assert got[0] == 3 and np.isnan(got[1]) and got[2] == 2.0**64


def test_astropy_reads_the_same(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    path = str(tmp_path / "table.fits")
    value = {"a": np.array([3, 100], "u8"), "b": np.array([[3, 100], [5, 6]], "u4")}
    schema = {"a": {"format": "D"}, "b": {"format": "2E"}}
    table.write(path, value, schema=schema, overwrite=True)
    with fits.open(path) as file:
        assert file[1].data["a"].tolist() == [3, 100]
        assert file[1].data["b"].tolist() == [[3, 100], [5, 6]]
