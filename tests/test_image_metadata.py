"""What is said about an image without reading it agrees with what a read returns."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

import torchfits


def test_the_shape_is_that_of_the_tensor_not_of_the_header(tmp_path: Path) -> None:
    """``read_shape`` gives rows first; ``NAXIS1`` counts columns.

    The number of pixels is the same in both orders, so only an image that is
    not square can show the mistake.
    """
    path = str(tmp_path / "nonsquare.fits")
    torchfits.write(path, torch.arange(30.0).reshape(5, 6))

    assert torchfits.read_shape(path, 0) == (-32, (5, 6))
    assert torchfits.read_tensor(path).shape == (5, 6)
    header = torchfits.read_header(path, 0)
    assert (header["NAXIS1"], header["NAXIS2"]) == (6, 5)


def test_the_scaling_of_the_header_is_the_one_a_read_applies(tmp_path: Path) -> None:
    """Unsigned pixels are stored as signed ones, with ``BZERO`` as the offset."""
    path = str(tmp_path / "unsigned.fits")
    values = np.arange(5, dtype=np.uint16) + 40000
    torchfits.write(path, values)

    header = torchfits.read_header(path, 0)
    assert (header["BITPIX"], header["BSCALE"], header["BZERO"]) == (16, 1, 32768)
    stored = torchfits.read_tensor(path, raw_scale=True)
    assert stored.dtype == torch.int16
    restored = stored.to(torch.int32) + header["BZERO"]
    assert torch.equal(restored, torch.from_numpy(values.astype(np.int32)))
    assert torch.equal(torchfits.read_tensor(path), torch.from_numpy(values))
