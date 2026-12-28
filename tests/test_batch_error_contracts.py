"""Native batch readers must attribute every failure to its path.

An error of ``read_images``/``read_hdus`` must propagate as an exception that
names the offending path (and HDU). They never return fewer tensors.
"""

from __future__ import annotations

import pytest
import torch
from torchfits import _native

import torchfits


@pytest.fixture()
def batch_trio(tmp_path):
    good1 = tmp_path / "good1.fits"
    good2 = tmp_path / "good2.fits"
    corrupt = tmp_path / "corrupt_mid.fits"
    torchfits.write(str(good1), torch.ones(4, 4), overwrite=True)
    torchfits.write(str(good2), torch.full((4, 4), 2.0), overwrite=True)
    corrupt.write_bytes(b"NOTAFITSFILE" + b"\x00" * 2880)
    return [str(good1), str(corrupt), str(good2)]


def test_read_images_corrupt_in_three_raises_naming_path(batch_trio):
    with pytest.raises(RuntimeError) as excinfo:
        _native.read_images(batch_trio, 0)
    assert "corrupt_mid.fits" in str(excinfo.value)


def test_read_images_missing_in_three_raises_naming_path(tmp_path, batch_trio):
    missing = str(tmp_path / "gone_missing.fits")
    paths = [batch_trio[0], missing, batch_trio[2]]
    with pytest.raises(RuntimeError) as excinfo:
        _native.read_images(paths, 0)
    assert "gone_missing.fits" in str(excinfo.value)


def test_read_images_all_good_returns_all(batch_trio):
    out = _native.read_images([batch_trio[0], batch_trio[2]], 0)
    assert len(out) == 2
    assert out[0].shape == (4, 4) and out[1].shape == (4, 4)


def test_read_images_empty_returns_empty():
    assert _native.read_images([], 0) == []


def test_read_hdus_corrupt_path_raises_naming_path(batch_trio):
    with pytest.raises(RuntimeError) as excinfo:
        _native.read_hdus(batch_trio[1], [0])
    assert "corrupt_mid.fits" in str(excinfo.value)


def test_read_hdus_bad_hdu_raises_naming_path_and_hdu(batch_trio):
    """A per-HDU failure must carry the path and HDU index in the exception
    text (error contracts: text INSIDE the exception)."""
    with pytest.raises(RuntimeError) as excinfo:
        _native.read_hdus(batch_trio[0], [0, 9])
    msg = str(excinfo.value)
    assert "good1.fits" in msg
    assert "9" in msg


def test_read_hdus_all_good_returns_all(batch_trio):
    with torchfits.open(batch_trio[0]) as hdul:
        n = len(hdul)
    out = _native.read_hdus(batch_trio[0], list(range(n)))
    assert len(out) == n
