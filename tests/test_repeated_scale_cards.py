"""A repeated BSCALE or BZERO scales by the card the image read applies.

The pixels follow CFITSIO: it opens an image HDU (and a random-groups array)
with the last card of a repeated name (ffgphd keeps each card it reads) and
reads a tile-compressed HDU's with fits_read_key, which finds the first.
Everything else took the header mapping's value, the first card: an image
with BSCALE 1 / BZERO 0 then 2 / 20 read as float32 [20, 22, 24, 26] while
its DataView said int16, the header transforms and the image metadata took
the pair (1, 0), a rewrite of the file (an HDUList write, ``torchfits
compress --split hdu``) stored its pixels under BSCALE 1, and the
random-groups decoder scaled by the first card. A tile-compressed image's
decoded cache copy kept both cards, so the plain copy read with the last.
The header mapping still shows the first card, as documented.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest
import torch

import torchfits
from torchfits.transforms import FITSHeaderNormalize, FITSHeaderScale


def _card(text: str) -> bytes:
    return text.ljust(80).encode("ascii")


def _plain(tmp_path: Path) -> str:
    """BITPIX 16, stored [[0, 1], [2, 3]], BSCALE 1 / BZERO 0 (an int16
    image) then BSCALE 2 / BZERO 20."""
    cards = [
        "SIMPLE  =                    T",
        "BITPIX  =                   16",
        "NAXIS   =                    2",
        "NAXIS1  =                    2",
        "NAXIS2  =                    2",
        "BSCALE  =                    1",
        "BZERO   =                    0",
        "BSCALE  =                    2",
        "BZERO   =                   20",
        "END",
    ]
    path = tmp_path / "plain.fits"
    header = b"".join(_card(c) for c in cards).ljust(2880)
    path.write_bytes(header + np.arange(4, dtype=">i2").tobytes().ljust(2880, b"\0"))
    return str(path)


def _compressed(tmp_path: Path) -> str:
    """A RICE image of stored [[0, 1], [2, 3]] with BSCALE 2 / BZERO 10, then
    BSCALE 3 / BZERO 30 appended to its header."""
    path = tmp_path / "compressed.fits"
    torchfits.write(
        str(path),
        np.arange(4, dtype=np.int16).reshape(2, 2),
        header={"BSCALE": 2.0, "BZERO": 10.0},
        compress="RICE",
        overwrite=True,
    )
    raw = bytearray(path.read_bytes())
    end = raw.find(b"XTENSION")
    while raw[end : end + 8] != b"END     ":
        end += 80
    added = _card("BSCALE  =                  3.0") + _card(
        "BZERO   =                 30.0"
    )
    assert raw[end + 80 : end + 240].strip() == b""  # room before the block ends
    raw[end : end + 240] = added + _card("END")
    path.write_bytes(bytes(raw))
    return str(path)


# (file, HDU, the pair the read applies, the pixels it reads)
CASES = {
    "image": (_plain, 0, (2.0, 20.0), [[20.0, 22.0], [24.0, 26.0]]),
    "tile-compressed": (_compressed, 1, (2.0, 10.0), [[10.0, 12.0], [14.0, 16.0]]),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_dtype_metadata_and_transforms_take_the_scale_the_read_applies(
    tmp_path: Path, case: str
) -> None:
    make, hdu, pair, pixels = CASES[case]
    path = make(tmp_path)
    data = torchfits.read(path, hdu=hdu)
    assert data.tolist() == pixels
    header = torchfits.read_header(path, hdu)
    assert header["BSCALE"] == (1 if case == "image" else 2.0)  # the first card
    with torchfits.open(path) as hdul:
        assert hdul[hdu].data.dtype == data.dtype
        assert hdul[hdu].dtype_str == str(data.dtype).replace("torch.", "")
    for scaler in (
        FITSHeaderScale.from_header(header),
        FITSHeaderScale.from_path(path, hdu),
    ):
        assert (scaler.bscale, scaler.bzero) == pair
    for norm in (FITSHeaderNormalize(header), FITSHeaderNormalize.from_path(path, hdu)):
        assert (norm.bscale, norm.bzero) == pair
    gz = path + ".gz"
    Path(gz).write_bytes(gzip.compress(Path(path).read_bytes()))
    assert torch.equal(torchfits.read(gz, hdu), torchfits.read(path, hdu))


@pytest.mark.parametrize("compress", [False, "RICE"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_a_rewrite_keeps_the_pixels_the_read_gives(
    tmp_path: Path, case: str, compress: bool | str
) -> None:
    make, hdu, _pair, pixels = CASES[case]
    path = make(tmp_path)
    out = str(tmp_path / "out.fits")
    with torchfits.open(path) as hdul:
        torchfits.write(out, hdul, overwrite=True, compress=compress)
    last = torchfits.read_num_hdus(out) - 1
    assert torchfits.read(out, hdu=last).tolist() == pixels


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_cli_split_keeps_the_pixels_the_read_gives(
    tmp_path: Path, case: str
) -> None:
    from torchfits.cli.main import main

    make, _hdu, _pair, pixels = CASES[case]
    path = make(tmp_path)
    out_dir = tmp_path / "split"
    assert main(["compress", path, "--split", "hdu", "--out-dir", str(out_dir)]) == 0
    (out,) = out_dir.glob("*.fits")
    assert torchfits.read(str(out), hdu=1).tolist() == pixels


def test_random_groups_scale_by_the_last_card(tmp_path: Path) -> None:
    cards = [
        "SIMPLE  =                    T",
        "BITPIX  =                   16",
        "NAXIS   =                    2",
        "NAXIS1  =                    0",
        "NAXIS2  =                    2",
        "GROUPS  =                    T",
        "PCOUNT  =                    1",
        "GCOUNT  =                    2",
        "BSCALE  =                    1",
        "BZERO   =                    0",
        "BSCALE  =                    2",
        "BZERO   =                   20",
        "END",
    ]
    path = tmp_path / "groups.fits"
    stored = np.array([100, 0, 1, 101, 2, 3], dtype=">i2").tobytes()
    path.write_bytes(
        b"".join(_card(c) for c in cards).ljust(2880) + stored.ljust(2880, b"\0")
    )
    groups = torchfits.read(str(path))
    assert groups.data.tolist() == [[20.0, 22.0], [24.0, 26.0]]


def test_the_decoded_copy_of_a_compressed_image_reads_its_pixels(
    tmp_path: Path,
) -> None:
    from torchfits._decoded import write_fits_layout

    path = _compressed(tmp_path)
    copy = tmp_path / "copy.fits"
    write_fits_layout(Path(path), copy)
    assert torch.equal(torchfits.read(str(copy), hdu=1), torchfits.read(path, hdu=1))
