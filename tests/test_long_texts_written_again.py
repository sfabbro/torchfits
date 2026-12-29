"""Texts of any length (``PA``, ``QA``) are still texts when a table is written again."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import torchfits
from torchfits import HDUList, TensorHDU

TEXTS = ["abc", "", "hello", "a somewhat longer text"]
BYTES = [torch.arange(n, dtype=torch.uint8) for n in (3, 0, 1, 2)]


@pytest.fixture(params=["PA", "QA", "1PA(30)"])
def source(request, tmp_path) -> str:
    path = str(tmp_path / "source.fits")
    torchfits.table.write(
        path,
        {"N": [1, 2, 3, 4], "S": TEXTS, "B": BYTES, "W": ["x", "y", "z", "zz"]},
        schema={"S": {"format": request.param, "unit": "name"}},
    )
    return path


def read_whole(path: str, source: str) -> None:
    with torchfits.open(source) as given, torchfits.open(path) as hdul:
        was, header = given[1].header, hdul[1].header
        assert header["TFORM2"].lstrip("1") == was["TFORM2"].lstrip("1")
        assert header["TFORM2"].lstrip("1")[:3] in ("PA(", "QA(")
        assert header["TFORM3"] == "1PB(3)"
        assert header["TUNIT2"] == "name"
        assert (header["TTYPE2"], header["TTYPE4"]) == ("S", "W")
    back = torchfits.table.read(path)
    assert back["S"].to_pylist() == TEXTS
    assert back["B"].to_pylist() == [cell.tolist() for cell in BYTES]
    assert back["W"].to_pylist() == ["x", "y", "z", "zz"]


def test_open_table(source: str, tmp_path: Path) -> None:
    out = str(tmp_path / "out.fits")
    with torchfits.open(source) as hdul:
        hdul.write(out)
        read_whole(out, source)
        HDUList([TensorHDU(), hdul[1]]).write(out, overwrite=True)
        read_whole(out, source)
        HDUList([TensorHDU(), hdul[1].materialize()]).write(out, overwrite=True)
        read_whole(out, source)


def test_dict_and_header(source: str, tmp_path: Path) -> None:
    out = str(tmp_path / "out.fits")
    data, header = torchfits.read(source, hdu=1, mode="table", return_header=True)
    torchfits.table.write(out, data, header=header)
    read_whole(out, source)
    torchfits.write(out, data, header=header, overwrite=True)
    read_whole(out, source)
    with torchfits.table.writer(out, header=header, overwrite=True) as writer:
        for rows in (slice(0, 1), slice(1, 2), slice(2, 4)):
            writer.write({name: column[rows] for name, column in data.items()})
    with torchfits.open(out) as hdul:
        assert hdul[1].header["TFORM2"].lstrip("1")[:2] in ("PA", "QA")
    assert torchfits.table.read(out)["S"].to_pylist() == TEXTS


def test_who_asks_for_bytes_gets_them(source: str, tmp_path: Path) -> None:
    out = str(tmp_path / "out.fits")
    data, header = torchfits.read(source, hdu=1, mode="table", return_header=True)
    torchfits.table.write(out, data, header=header, schema={"S": {"format": "PB"}})
    assert torchfits.table.read(out)["S"].to_pylist()[0] == [97, 98, 99]
    # Another column with that name is no text.
    data["S"] = [torch.arange(n) for n in (1, 0, 2, 3)]
    torchfits.table.write(out, data, header=header, overwrite=True)
    assert torchfits.table.read(out)["S"].to_pylist() == [[0], [], [0, 1], [0, 1, 2]]


def test_a_column_of_empty_texts(tmp_path: Path) -> None:
    source, out = str(tmp_path / "source.fits"), str(tmp_path / "out.fits")
    torchfits.table.write(source, {"S": ["", ""]}, schema={"S": {"format": "PA"}})
    data, header = torchfits.read(source, hdu=1, mode="table", return_header=True)
    torchfits.table.write(out, data, header=header)
    assert torchfits.table.read(out)["S"].to_pylist() == ["", ""]
