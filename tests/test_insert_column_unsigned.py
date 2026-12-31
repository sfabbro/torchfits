"""insert_column / replace_column infer the TZERO convention like table.write.

uint16/uint32/uint64 used to raise TypeError ("FITS has no native unsigned
... format") and int8 had no inferable TFORM at all, although table.write,
append_rows and update_rows accept those dtypes.
"""

import numpy as np
import pytest
import torch

import torchfits
from torchfits import table

CASES = [
    (np.uint16, "1I", 32768, torch.uint16),
    (np.uint32, "1J", 2147483648, torch.uint32),
    (np.uint64, "1K", 2**63, torch.uint64),
    (np.int8, "1B", -128, torch.int8),
]


def _values(dt):
    info = np.iinfo(dt)
    return np.array([info.min, 1, info.max], dtype=dt)


@pytest.mark.parametrize(("dt", "tform", "tzero", "tdtype"), CASES)
@pytest.mark.parametrize("as_torch", [False, True])
def test_insert_column_infers_offset_convention(
    tmp_path, dt, tform, tzero, tdtype, as_torch
):
    path = str(tmp_path / "t.fits")
    table.write(path, {"X": np.arange(3)})
    values = _values(dt)
    table.insert_column(path, "U", torch.from_numpy(values) if as_torch else values)

    reference = str(tmp_path / "ref.fits")
    table.write(reference, {"X": np.arange(3), "U": values})
    for p in (path, reference):
        header = torchfits.read_header(p, 1)
        assert header["TFORM2"].lstrip("1") == tform[-1]
        assert int(header["TZERO2"]) == tzero
    got = table.read_torch(path, hdu=1)["U"]
    assert got.dtype == tdtype
    assert got.tolist() == values.tolist()


@pytest.mark.parametrize(("dt", "tform", "tzero", "tdtype"), CASES)
def test_replace_column_infers_offset_convention(tmp_path, dt, tform, tzero, tdtype):
    path = str(tmp_path / "t.fits")
    table.write(path, {"X": np.arange(3), "Y": np.arange(3.0)})
    # Dropping the format lets replace_column infer it from the new values.
    table.drop_columns(path, ["Y"])
    table.insert_column(path, "Y", _values(dt))
    table.replace_column(path, "Y", _values(dt)[::-1].copy())
    header = torchfits.read_header(path, 1)
    assert header["TFORM2"].lstrip("1") == tform[-1]
    assert int(header["TZERO2"]) == tzero
    got = table.read_torch(path, hdu=1)["Y"]
    assert got.dtype == tdtype
    assert got.tolist() == _values(dt)[::-1].tolist()


@pytest.mark.parametrize(
    ("dt", "values", "tform"),
    [
        (np.int8, [-128, 1, 127], "I6"),
        (np.uint16, [0, 1, 65535], "I11"),
        (np.uint32, [0, 1, 2**32 - 1], "I20"),
        (np.uint64, [0, 1, 2**40], "I20"),
    ],
)
@pytest.mark.parametrize("as_torch", [False, True])
def test_ascii_table_takes_offset_dtypes_as_table_write_does(
    tmp_path, dt, values, tform, as_torch
):
    # insert_column refused these on an ASCII table, although table.write
    # writes them: their values, in a signed Iw field (no TZERO convention).
    arr = np.array(values, dtype=dt)
    column = torch.from_numpy(arr) if as_torch else arr
    path = str(tmp_path / "a.fits")
    table.write(path, {"X": np.arange(3)}, table_type="ascii")
    table.insert_column(path, "U", column)
    written = str(tmp_path / "w.fits")
    table.write(written, {"X": np.arange(3), "U": column}, table_type="ascii")
    for p in (path, written):
        header = torchfits.read_header(p, 1)
        assert (header["TFORM2"], header.get("TZERO2")) == (tform, None)
        assert table.read(p).column("U").to_pylist() == values


def test_ascii_table_refuses_uint64_past_int64_as_table_write_does(tmp_path):
    path = str(tmp_path / "a.fits")
    table.write(path, {"X": np.arange(2)}, table_type="ascii")
    before = open(path, "rb").read()
    # Checked as the row mutations check an ASCII field: its I20 field holds
    # the integers up to 2**53, which a float64 holds exactly.
    with pytest.raises(ValueError, match=r"'I20': 1 value\(s\) fall outside"):
        table.insert_column(path, "U", np.array([0, 2**64 - 1], np.uint64))
    assert open(path, "rb").read() == before


def test_insert_column_infers_a_uint8_matrix_as_bytes(tmp_path):
    # A (3, 4) uint8 array was inferred as TFORM 4A and refused with
    # "Column 'pix' string dtype is not supported"; table.write gives 4B.
    path = str(tmp_path / "u8.fits")
    table.write(path, {"id": np.arange(3, dtype=np.int32)}, overwrite=True)
    pix = np.zeros((3, 4), np.uint8)
    pix[0] = [1, 2, 3, 4]
    table.insert_column(path, "pix", pix)
    assert torchfits.read_header(path, 1)["TFORM2"] == "4B"
    assert table.read(path).column("pix").to_pylist() == pix.tolist()


def test_python_integers_in_an_array_of_objects(tmp_path):
    """NumPy makes float64 of integers beyond int64, and the column was rounded."""
    path = str(tmp_path / "ids.fits")
    ids = [2**63 + 1, 1, 2**64 - 1]
    table.write(path, {"n": np.arange(3)})
    table.insert_column(path, "id", np.array(ids, dtype=object))
    assert table.read(path)["id"].to_pylist() == ids
