"""A list of HDUs reads as one open and returns what one-HDU reads return.

``torchfits.read(path, hdu=[...])`` with the default ``mmap="auto"`` takes the
native multi-HDU read (one CFITSIO open); it must give the same tensors as a
read of each HDU on its own, for every image kind a file may mix.
"""

from __future__ import annotations

import torch

import torchfits
from torchfits.hdu import HDUList, TensorHDU


def _mixed_file(path) -> str:
    g = torch.Generator().manual_seed(7)
    f32 = torch.randn(17, 23, generator=g)
    i16 = torch.randint(-3000, 3000, (9, 11), dtype=torch.int16, generator=g)
    u16 = torch.randint(0, 60000, (8, 8), dtype=torch.int32, generator=g).to(
        torch.uint16
    )
    i32 = torch.randint(-(2**30), 2**30, (5, 7), dtype=torch.int32, generator=g)
    cube = torch.randn(3, 6, 4, generator=g).double()
    hdus = [
        TensorHDU(torch.empty(0)),
        TensorHDU(f32, {"EXTNAME": "F32"}),
        TensorHDU(i16, {"EXTNAME": "SCALED", "BSCALE": 0.5, "BZERO": 10.0}),
        TensorHDU(u16, {"EXTNAME": "U16"}),
        TensorHDU(i32, {"EXTNAME": "BLANKED", "BLANK": int(i32[0, 0])}),
        TensorHDU(cube, {"EXTNAME": "CUBE"}),
    ]
    HDUList(hdus).write(str(path), overwrite=True)
    torchfits.write(str(path) + ".rice.fits", f32, compress="RICE", overwrite=True)
    return str(path)


def _same(got, want):
    assert len(got) == len(want)
    for a, b in zip(got, want):
        assert a.dtype == b.dtype
        assert a.shape == b.shape
        assert torch.equal(torch.nan_to_num(a), torch.nan_to_num(b))
        assert torch.equal(torch.isnan(a), torch.isnan(b))


def test_an_hdu_list_matches_one_hdu_reads(tmp_path):
    path = _mixed_file(tmp_path / "mixed.fits")
    hdus = [1, 2, 3, 4, 5]
    want = [torchfits.read(path, hdu=h) for h in hdus]
    _same(torchfits.read(path, hdu=hdus), want)
    _same(torchfits.read(path, hdu=hdus), want)  # replayed plan
    _same(torchfits.read(path, hdu=[5, 2, 2]), [want[4], want[1], want[1]])


def test_an_hdu_list_with_a_compressed_image_matches(tmp_path):
    path = _mixed_file(tmp_path / "mixed.fits") + ".rice.fits"
    want = [torchfits.read(path, hdu=1)]
    _same(torchfits.read(path, hdu=[1]), want)
    primary_and_image = [torchfits.read(path, hdu=h) for h in (1, 1)]
    _same(torchfits.read(path, hdu=[1, 1]), primary_and_image)
