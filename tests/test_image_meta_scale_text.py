"""BSCALE/BZERO card text in the image metadata the read policy uses.

``BSCALE = F`` used to become ``float(False) == 0.0`` while the reader returned
the stored integers unscaled, and ``BSCALE = 2.5D0`` from ``read_header_dict``
fell back to 1.0 because ``float()`` rejects a D exponent.

CFITSIO reads an image's BSCALE and BZERO as bare numbers when it opens the
HDU (ffgphd): a card that is no number (a logical, a quoted string) counts
as 1 or 0 while the other card still applies, and an empty BSCALE is 0. The
readers decided the dtype from fits_read_key and the equivalent type, which
read F as 0 and '2.0' as 2, so with ``BSCALE = F`` and ``BZERO = 5`` an
int16 image read as its stored integers from read() but as stored + 5 from
open()[0].data, and the metadata said (1, 0). Every reader and the
metadata now follow CFITSIO.
"""

from __future__ import annotations

import gzip
import warnings
from pathlib import Path

import numpy as np
import pytest

import torch

import torchfits
from torchfits._hdu.dataview import scale_card_values, scale_pair


def _scale(path: str) -> tuple[float, float]:
    return scale_pair(*scale_card_values(torchfits.read_header(path, 0)))


STORED = {8: ">u1", 16: ">i2", 32: ">i4", 64: ">i8"}


def _int16_image(
    path: Path, cards: list[str], values: list[int], bitpix: int = 16
) -> str:
    head = [
        "SIMPLE  =                    T",
        f"BITPIX  = {bitpix:20d}",
        "NAXIS   =                    2",
        "NAXIS1  =                    2",
        "NAXIS2  =                    2",
        *cards,
        "END",
    ]
    text = "".join(card.ljust(80) for card in head).encode("ascii")
    text += b" " * (-len(text) % 2880)
    data = np.array(values, dtype=STORED[bitpix]).tobytes()
    path.write_bytes(text + data + b"\0" * (-len(data) % 2880))
    return str(path)


def test_logical_bscale_is_not_a_zero_scale(tmp_path: Path) -> None:
    path = _int16_image(
        tmp_path / "f.fits",
        ["BSCALE  =                    F", "BZERO   =                  5.0"],
        [1, 2, 3, 4],
    )
    with pytest.warns(UserWarning, match="BSCALE = F is not a number"):
        scale = _scale(path)
    # CFITSIO reads the pixels with BSCALE = 1 and BZERO = 5 (ffgphd); the
    # readers and the metadata say the same.
    assert scale == (1.0, 5.0)
    pixels = torchfits.read(path, mmap=False, use_cache=False)
    assert pixels.dtype == torch.float32
    assert pixels.tolist() == [[6.0, 7.0], [8.0, 9.0]]


BSCALE_F = "BSCALE  =                    F"
BZERO_5 = "BZERO   =                    5"
# name -> (BITPIX, cards, the (BSCALE, BZERO) CFITSIO reads the pixels with,
# the dtype every reader returns, the card the metadata warns about)
NO_NUMBER = {
    "bscale_f_uint8": (8, [BSCALE_F, BZERO_5], (1.0, 5.0), "float32", "BSCALE = F"),
    "bscale_f_int16": (16, [BSCALE_F, BZERO_5], (1.0, 5.0), "float32", "BSCALE = F"),
    "bscale_f_int32": (32, [BSCALE_F, BZERO_5], (1.0, 5.0), "float64", "BSCALE = F"),
    "bscale_f_int64": (64, [BSCALE_F, BZERO_5], (1.0, 5.0), "float64", "BSCALE = F"),
    "bscale_t": (
        16,
        ["BSCALE  =                    T", BZERO_5],
        (1.0, 5.0),
        "float32",
        "BSCALE = T",
    ),
    "bscale_quoted": (
        16,
        ["BSCALE  = '2.0'", BZERO_5],
        (1.0, 5.0),
        "float32",
        "BSCALE = '2.0'",
    ),
    "bzero_f": (
        16,
        ["BSCALE  =                    2", "BZERO   =                    F"],
        (2.0, 0.0),
        "float32",
        "BZERO = F",
    ),
    # An empty value parses as 0: every pixel is BZERO.
    "bscale_empty": (16, ["BSCALE  =", BZERO_5], (0.0, 5.0), "float32", None),
    # The integer conventions still follow from the pair.
    "bscale_f_int8": (
        8,
        [BSCALE_F, "BZERO   =                 -128"],
        (1.0, -128.0),
        "int8",
        "BSCALE = F",
    ),
    "bscale_f_uint16": (
        16,
        [BSCALE_F, "BZERO   =                32768"],
        (1.0, 32768.0),
        "uint16",
        "BSCALE = F",
    ),
}


@pytest.mark.parametrize("name", list(NO_NUMBER))
def test_scale_card_that_is_no_number_reads_as_cfitsio_does(
    tmp_path: Path, name: str
) -> None:
    bitpix, cards, scale, dtype, warned = NO_NUMBER[name]
    path = _int16_image(tmp_path / "f.fits", cards, [1, 2, 3, 4], bitpix)
    gz = tmp_path / "f.fits.gz"
    gz.write_bytes(gzip.compress(Path(path).read_bytes()))
    for source in (path, str(gz)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert _scale(source) == scale, source
        said = [str(w.message) for w in caught]
        if warned is None:
            assert not said, source
        else:
            assert any(m.startswith(f"{warned} is not a number") for m in said), said

    stored = np.array([[1, 2], [3, 4]], dtype=STORED[bitpix])
    want = (stored.astype(np.float64) * scale[0] + scale[1]).astype(dtype)
    with torchfits.open_subset_reader(path, 0) as reader:
        subset = reader.read_subset(0, 0, 2, 2)
    with torchfits.open(path) as hdul:
        reads = {"to_tensor": hdul[0].to_tensor(), "data": hdul[0].data[0:2, 0:2]}
        labels = {
            "DataView.dtype": str(hdul[0].data.dtype).replace("torch.", ""),
            "dtype_str": hdul[0].dtype_str,
        }
    reads.update(
        {
            "read": torchfits.read(path, mmap=False, use_cache=False),
            "read mmap": torchfits.read(path, mmap=True, use_cache=False),
            "read cached": torchfits.read(path),
            "read gz": torchfits.read(str(gz)),
            "read_subset": torchfits.read_subset(path, 0, 0, 0, 2, 2),
            "open_subset_reader": subset,
        }
    )
    wrong: dict[str, object] = {
        label: (str(got.dtype), got.flatten().tolist())
        for label, got in reads.items()
        if got.numpy().dtype != want.dtype or not np.array_equal(got.numpy(), want)
    }
    wrong.update({label: kind for label, kind in labels.items() if kind != dtype})
    assert not wrong, f"want {dtype} {want.flatten().tolist()}, got {wrong}"


def test_d_exponent_scale_is_a_fits_float(tmp_path: Path) -> None:
    path = _int16_image(
        tmp_path / "d.fits",
        [
            "BSCALE  =                2.5D0",
            "BZERO   =                1.0D1",
            "BLANK   =                 -999",
        ],
        [1, 2, 3, -999],
    )
    assert _scale(path) == (2.5, 10.0)
    pixels = torchfits.read(path, use_cache=False).flatten().tolist()
    assert pixels[:3] == [12.5, 15.0, 17.5]
