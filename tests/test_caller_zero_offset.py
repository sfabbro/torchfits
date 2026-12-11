"""A caller offset of 0 means zero.

uint16 / uint32 / int8 data is stored through the FITS offset conventions
(TZERO/BZERO = 32768, 2**31, -128). The convention shift ran even when the
caller set the offset to 0, and the caller's card was written anyway, so the
stored codes were shifted under ``TZERO = 0``: uint16 [0, 1, 32768, 65535]
read back as [-32768, -32767, 0, 32767] and int8 [-128, -1, 0, 127] as
[0, 127, 128, 255].
"""

import numpy as np
import pytest

import torchfits
import torchfits._C as cpp
import torchfits.table as table

U16 = [0, 1, 32768, 65535]
I8 = [-128, -1, 0, 127]


@pytest.mark.parametrize(
    "kwargs, tform",
    [
        ({"schema": {"c": {"bzero": 0}}}, "J"),
        ({"header": {"TZERO1": 0}}, "J"),
        ({"schema": {"c": {"bzero": 0, "format": "J"}}}, "J"),
        ({"schema": {"c": {"bzero": 0, "format": "K"}}}, "K"),
    ],
)
def test_uint16_column_with_tzero_zero(tmp_path, kwargs, tform):
    path = str(tmp_path / "t.fits")
    table.write(path, {"c": np.array(U16, np.uint16)}, **kwargs)
    header = torchfits.read_header(path, hdu=1)
    assert header["TZERO1"] == 0
    assert header["TFORM1"] == tform
    assert table.read(path).column("c").to_pylist() == U16


def test_int8_column_with_bzero_zero(tmp_path):
    path = str(tmp_path / "t.fits")
    table.write(path, {"c": np.array(I8, np.int8)}, schema={"c": {"bzero": 0}})
    header = torchfits.read_header(path, hdu=1)
    assert (header["TFORM1"], header["TZERO1"]) == ("I", 0)
    assert table.read(path).column("c").to_pylist() == I8


def test_caller_offset_that_does_not_fit_is_refused(tmp_path):
    path = str(tmp_path / "t.fits")
    with pytest.raises(ValueError, match="do not fit TFORM I"):
        table.write(
            path,
            {"c": np.array(U16, np.uint16)},
            schema={"c": {"bzero": 0, "format": "I"}},
        )


def test_caller_offset_moves_tnull(tmp_path):
    path = str(tmp_path / "t.fits")
    table.write(
        path,
        {"c": np.array([0, 7, 65535], np.uint16)},
        schema={"c": {"bzero": 0, "null": 7}},
    )
    assert torchfits.read_header(path, hdu=1)["TNULL1"] == 7
    assert table.read(path).column("c").to_pylist() == [0, None, 65535]


def test_convention_offset_still_written(tmp_path):
    path = str(tmp_path / "t.fits")
    table.write(path, {"c": np.array(U16, np.uint16)})
    header = torchfits.read_header(path, hdu=1)
    assert (header["TFORM1"], header["TZERO1"]) == ("I", 32768)
    assert table.read(path).column("c").to_pylist() == U16


@pytest.mark.parametrize(
    "values, dtype, bzero",
    [
        (U16, np.uint16, 32768),
        (I8, np.int8, -128),
        ([0, 1, 2**31, 2**32 - 1], np.uint32, 2147483648),
    ],
)
def test_native_image_writes_the_offset_it_used(tmp_path, values, dtype, bzero):
    path = str(tmp_path / "i.fits")
    data = np.array(values, dtype)
    cpp.write_fits_file(path, [{"data": data, "header": {"BZERO": 0}}], True)
    assert torchfits.read(path).tolist() == values
    assert torchfits.read_header(path)["BZERO"] == bzero
