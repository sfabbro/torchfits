"""BLANK is a stored code, under the int8 and unsigned BZERO conventions too.

The readers took the int8/uint16/uint32/uint64 convention path whenever
BSCALE = 1 and BZERO was the convention offset, and never looked at BLANK:
a stored int16 5 under BZERO = 32768 and BLANK = 5 read back as uint16 32773
(astropy reads NaN). The writers kept a caller BLANK given in the pixels' own
values, which names a different stored code under the offset: int8 [-1, 7]
with BLANK = -1 read back [-1, 7], and uint16 BLANK = 0 marked pixel 32768.
"""

import math

import numpy as np
import pytest
import torch

import torchfits


def _image(path, bitpix, stored, cards):
    lines = [
        "SIMPLE  =                    T",
        f"BITPIX  = {bitpix:20d}",
        "NAXIS   =                    2",
        f"NAXIS1  = {len(stored):20d}",
        "NAXIS2  =                    1",
    ]
    lines += [f"{k:<8}= {v:>20}" for k, v in cards]
    header = "".join(line.ljust(80) for line in lines + ["END"]).encode()
    header = header.ljust(-(-len(header) // 2880) * 2880, b" ")
    dt = {8: ">u1", 16: ">i2", 32: ">i4", 64: ">i8"}[bitpix]
    data = np.array(stored, dtype=dt).tobytes()
    data = data.ljust(-(-len(data) // 2880) * 2880, b"\0")
    with open(path, "wb") as f:
        f.write(header + data)


def _values(t):
    return [None if math.isnan(v) else v for v in t.reshape(-1).tolist()]


@pytest.mark.parametrize(
    "bitpix, bzero, want",
    [
        (16, 32768, [32771.0, None, 32775.0]),
        (32, 2147483648, [2147483651.0, None, 2147483655.0]),
        (64, 9223372036854775808, [float(2**63 + 3), None, float(2**63 + 7)]),
        (8, -128, [-125.0, None, -121.0]),
    ],
)
def test_blank_applies_before_the_unsigned_offset(tmp_path, bitpix, bzero, want):
    path = str(tmp_path / "b.fits")
    _image(path, bitpix, [3, 5, 7], [("BZERO", bzero), ("BLANK", 5)])
    for kw in ({}, {"mmap": False}, {"mmap": True}, {"use_cache": False}):
        got = torchfits.read(path, **kw)
        assert got.is_floating_point(), kw
        assert _values(got) == want, kw
    assert _values(torchfits.read_subset(path, 0, 0, 0, 3, 1)) == want
    with torchfits.open_subset_reader(path, hdu=0) as reader:
        assert _values(reader(0, 0, 3, 1)) == want
    with torchfits.open(path) as hdul:
        assert hdul[0].data.dtype == hdul[0].to_tensor().dtype


def test_logical_blank_keeps_the_convention(tmp_path):
    path = str(tmp_path / "b.fits")
    _image(path, 16, [3, 5], [("BZERO", 32768), ("BLANK", "T")])
    got = torchfits.read(path)
    assert got.dtype == torch.uint16
    assert got.tolist() == [[32771, 32773]]


@pytest.mark.parametrize("compress", [False, True])
def test_int8_value_blank_is_written_as_its_stored_code(tmp_path, compress):
    path = str(tmp_path / "i8.fits")
    data = torch.tensor([-1, 7], dtype=torch.int8)
    torchfits.write(path, data, header={"BLANK": -1}, compress=compress)
    hdu = 1 if compress else 0
    assert torchfits.read_header(path, hdu=hdu)["BLANK"] == 127
    assert _values(torchfits.read(path, hdu=hdu)) == [None, 7.0]


def test_int8_value_blank_through_int_to_float(tmp_path):
    path = str(tmp_path / "i8f.fits")
    data = torch.tensor([-1, 7], dtype=torch.int8)
    torchfits.write(path, data, header={"BLANK": -1}, compress=True, int_to_float=True)
    assert _values(torchfits.read(path, hdu=1)) == [None, 7.0]


@pytest.mark.parametrize(
    "kwargs", [{}, {"compress": True}, {"compress": True, "int_to_float": True}]
)
def test_uint16_value_blank_marks_that_pixel(tmp_path, kwargs):
    path = str(tmp_path / "u16.fits")
    data = torch.tensor([0, 1, 32768, 65535], dtype=torch.uint16)
    torchfits.write(path, data, header={"BLANK": 0}, **kwargs)
    hdu = 1 if kwargs else 0
    assert _values(torchfits.read(path, hdu=hdu)) == [None, 1.0, 32768.0, 65535.0]


def test_stored_code_header_from_a_file_is_kept(tmp_path):
    path = str(tmp_path / "u16.fits")
    data = torch.tensor([0, 1, 32768, 65535], dtype=torch.uint16)
    header = {"BSCALE": 1, "BZERO": 32768, "BLANK": -32768}
    torchfits.write(path, data, header=header)
    assert torchfits.read_header(path)["BLANK"] == -32768
    assert _values(torchfits.read(path)) == [None, 1.0, 32768.0, 65535.0]


def test_blank_outside_the_pixel_values_is_refused(tmp_path):
    with pytest.raises(ValueError, match="outside the uint16 pixel values"):
        torchfits.write(
            str(tmp_path / "x.fits"),
            torch.tensor([0, 1], dtype=torch.uint16),
            header={"BLANK": -1},
        )


@pytest.mark.parametrize(
    "bitpix, bzero, stored, mean",
    [
        (16, 32768, [-32768, -32767, 0, 32767], (0 + 1 + 65535) / 3),
        (32, 2147483648, [-2147483648, -2147483647, 0, 2147483647], (1 + 2**32) / 3),
        (8, -128, [0, 127, 128, 255], (-1 + 0 + 127) / 3),
    ],
)
def test_cli_stats_counts_the_blank_pixel(
    tmp_path, capsys, bitpix, bzero, stored, mean
):
    import json

    from torchfits.cli.main import main

    path = str(tmp_path / "s.fits")
    _image(path, bitpix, stored, [("BZERO", bzero), ("BLANK", 0)])
    assert main(["stats", path, "-f", "json"]) == 0
    row = json.loads(capsys.readouterr().out)[0]
    assert row["nbad"] == 1
    assert row["mean"] == pytest.approx(mean)


def test_cli_identity_transform_keeps_the_blank_pixel(tmp_path):
    from torchfits.cli.main import main

    src, out = str(tmp_path / "u.fits"), str(tmp_path / "o.fits")
    _image(src, 16, [-32768, -32767, 0, 32767], [("BZERO", 32768), ("BLANK", 0)])
    argv = ["transform", src, "-o", out, "--name", "AffineTransform:scale=1,offset=0"]
    assert main(argv) == 0
    assert _values(torchfits.read(out)) == [0.0, 1.0, None, 65535.0]
