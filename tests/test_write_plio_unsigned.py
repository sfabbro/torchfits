"""uint16 images compress with PLIO_1.

The writer converted uint16 to signed int16 codes (value - 32768) before the
compressed writer, and PLIO only stores values in [0, 2**24): status 413.
"""

import numpy as np
import pytest
import torch

import torchfits


@pytest.mark.parametrize("wrap", [lambda x: x, lambda x: [x], lambda x: {"data": x}])
def test_uint16_plio_roundtrip(tmp_path, wrap):
    path = str(tmp_path / "plio.fits")
    img = torch.tensor([[65535, 1, 2, 3], [0, 40000, 7, 8]], dtype=torch.uint16)
    torchfits.write(path, wrap(img), compress="PLIO_1")
    header = torchfits.read_header(path, 1, decompress=False)
    assert header["ZCMPTYPE"] == "PLIO_1" and float(header["BZERO"]) == 32768.0
    got = torchfits.read(path, hdu=1)
    assert got.dtype == torch.uint16 and torch.equal(got, img)


@pytest.mark.parametrize(
    ("dtype", "value"),
    [(np.int32, 2**24), (np.int32, -1), (np.int16, -5), (np.uint32, 5)],
)
def test_plio_out_of_range_pixels_are_refused_up_front(tmp_path, dtype, value):
    # PLIO_1 stores 0..2**24-1 only; CFITSIO failed mid-write with a bare
    # "error compressing image" (status 413). uint32 pixels are stored offset
    # by -2**31, so every ordinary uint32 image hit it.
    path = tmp_path / "plio.fits"
    with pytest.raises(ValueError, match=r"PLIO_1 can only store pixel values") as info:
        torchfits.write(
            str(path), np.full((4, 4), value, dtype=dtype), compress="PLIO_1"
        )
    assert not path.exists()
    # The uint32 offset explains only a uint32 image's stored values.
    assert ("uint32 images are stored offset" in str(info.value)) == (
        dtype is np.uint32
    )


_CODES = (torch.arange(16, dtype=torch.int32).reshape(4, 4) * 100 - 32768).to(
    torch.int16
)


@pytest.mark.parametrize("key", ["BZERO", "bzero", "BZERO ", "HIERARCH BZERO"])
def test_plio_reads_the_unsigned_offset_in_any_key_spelling(tmp_path, key):
    # int16 codes with BZERO = 32768 are uint16 pixels, and PLIO_1 is handed
    # those. A "bzero", padded or HIERARCH BZERO card is the BZERO card the
    # file gets, yet only the plain spelling was read and the others were
    # refused as negative pixels (1.4.0 did the same).
    path = str(tmp_path / "plio.fits")
    torchfits.write(path, _CODES, header={key: 32768}, compress="PLIO_1")
    got = torchfits.read(path, hdu=1)
    assert got.dtype == torch.uint16
    assert torch.equal(got.to(torch.int32), _CODES.to(torch.int32) + 32768)


@pytest.mark.parametrize("key", ["BSCALE", "bscale", "BSCALE ", "HIERARCH BSCALE"])
def test_plio_reads_a_scale_in_any_key_spelling(tmp_path, key):
    # With BSCALE = 2 the codes are not uint16 pixels and PLIO_1 cannot store
    # them. A "bscale" or padded BSCALE card was not read, so the codes were
    # handed to PLIO_1 as uint16 and the file read back doubled (1.4.0 did
    # the same).
    path = tmp_path / "plio.fits"
    with pytest.raises(ValueError, match=r"PLIO_1 can only store pixel values"):
        torchfits.write(
            str(path), _CODES, header={"BZERO": 32768, key: 2.0}, compress="PLIO_1"
        )
    assert not path.exists()
