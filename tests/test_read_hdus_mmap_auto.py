"""``read_hdus`` takes ``mmap`` as ``read`` does, ``"auto"`` by default, and
the pixels are the same with every value."""

from __future__ import annotations

import pytest
import torch

import torchfits


@pytest.fixture
def mef(tmp_path):
    path = tmp_path / "mef.fits"
    planes = [
        torch.zeros(0),
        torch.arange(12, dtype=torch.int32).reshape(3, 4),
        torch.arange(12, dtype=torch.float32).reshape(3, 4),
    ]
    torchfits.write(str(path), planes, overwrite=True)
    return str(path), planes[1:]


@pytest.mark.parametrize("mmap", ["default", "auto", " AUTO", True, False])
def test_mmap_is_taken_like_in_read(mef, mmap):
    path, planes = mef
    kwargs = {} if mmap == "default" else {"mmap": mmap}
    out = torchfits.read_hdus(path, [1, 2], **kwargs)
    for got, want in zip(out, planes):
        assert torch.equal(got, want)


@pytest.mark.parametrize("bad", ["yes", 1, None])
def test_other_mmap_values_are_refused(mef, bad):
    path, _ = mef
    with pytest.raises(ValueError, match="mmap must be bool or 'auto'"):
        torchfits.read_hdus(path, [1, 2], mmap=bad)
