"""Integers of a type that FITS stores with an offset, under a format of another type.

The offset belongs to one format for each of these types. Under any other one it made
columns that Astropy cannot read, and that torchfits has read as float64.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyarrow as pa
import pytest
import torch

import torchfits
from torchfits import table

fits = pytest.importorskip("astropy.io.fits")

OWN = {"int8": "B", "uint16": "I", "uint32": "J", "uint64": "K"}
STORED = {"B": "uint8", "I": "int16", "J": "int32", "K": "int64"}
VALUES = [1, 5, 120]


def _write(path: str, value: Any, format: str) -> None:
    table.write(path, {"V": value}, schema={"V": {"format": format}})


def _stream(path: str, value: Any, format: str) -> None:
    with table.writer(path, schema={"V": {"format": format}}) as out:
        out.write({"V": value[:1]})
        out.write({"V": value[1:]})


def _insert_column(path: str, value: Any, format: str) -> None:
    table.write(path, {"A": np.zeros(len(value))})
    table.insert_column(path, "V", value, format=format)


def _append(path: str, value: Any, format: str) -> None:
    table.write(path, {"V": value[:1]}, schema={"V": {"format": format}})
    table.append_rows(path, {"V": value[1:]})


WAYS = [_write, _stream, _insert_column, _append]


def _number(header: Any) -> int:
    return next(n for n in (1, 2) if header.get(f"TTYPE{n}") == "V")


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("dtype", OWN)
@pytest.mark.parametrize("code", STORED)
@pytest.mark.parametrize("shape", ["", "2", "P"])
def test_the_numbers_are_stored_as_they_are(tmp_path, way, dtype, code, shape):
    path = str(tmp_path / "a.fits")
    column = np.array(VALUES, dtype=dtype)
    value: Any = column
    if shape == "2":
        value = np.stack([column, column[::-1]], axis=1)
    elif shape == "P":
        value = [column[:2], column[2:], column]
    way(path, value, shape + code)

    header = torchfits.read_header(path, 1)
    number = _number(header)
    zero = header.get(f"TZERO{number}")
    kept = dtype if code == OWN[dtype] else STORED[code]
    assert (zero is not None) == (code == OWN[dtype])
    found = torchfits.read(path, 1)["V"]
    if shape != "P":
        assert found.dtype == getattr(torch, kept)
        assert found.tolist() == value.tolist()
        there = fits.getdata(path, 1)["V"]
        assert there.reshape(value.shape).tolist() == value.tolist()
        return
    for cell, right, other in zip(found, value, fits.getdata(path, 1)["V"]):
        assert cell.dtype == getattr(torch, kept)
        assert cell.tolist() == right.tolist()
        if zero is None:  # (Astropy adds an offset to the first cell only)
            assert np.asarray(other).tolist() == right.tolist()


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize(
    "dtype, code", [("uint32", "I"), ("uint64", "J"), ("int8", "B")]
)
def test_numbers_that_do_not_fit(tmp_path, way, dtype, code):
    """The error has the numbers that somebody wrote, and not those less an offset."""
    path = str(tmp_path / "a.fits")
    if dtype == "int8":  # which has an offset under B
        way(path, np.array([-128, 127], dtype=dtype), code)
        assert torchfits.read(path, 1)["V"].tolist() == [-128, 127]
        return
    with pytest.raises(ValueError, match="3000000000|1 value.s. fall outside"):
        way(path, np.array([1, 3_000_000_000], dtype=dtype), code)


@pytest.mark.parametrize("code", ["J", "K"])
def test_with_missing_numbers(tmp_path, code):
    path = str(tmp_path / "a.fits")
    masked = np.ma.MaskedArray(np.array([1, 7, 65535], "u2"), mask=[False, True, False])
    for value in (masked, pa.array([1, None, 65535], pa.uint16())):
        table.write(path, {"V": value}, schema={"V": {"format": code}}, overwrite=True)
        assert table.read(path, 1)["V"].to_pylist() == [1, None, 65535]
        assert "TZERO1" not in torchfits.read_header(path, 1)
        there = fits.open(path)[1]
        assert there.data["V"][[0, 2]].tolist() == [1, 65535]


def test_an_offset_of_the_caller_stays(tmp_path):
    path = str(tmp_path / "a.fits")
    schema = {"V": {"format": "J", "bzero": 32768}}
    table.write(path, {"V": np.array(VALUES, "u2")}, schema=schema)
    assert torchfits.read_header(path, 1)["TZERO1"] == 32768
    assert torchfits.read(path, 1)["V"].tolist() == VALUES
