"""A file-backed TensorHDU reports the image it holds, compressed or not.

A tile-compressed image is stored as a BINTABLE of tiles: its NAXISn/BITPIX
describe that table (``NAXIS1 = 8`` bytes per row, ``BITPIX = 8``), and the
image geometry lives in ZNAXISn/ZBITPIX. ``shape_str`` / ``dtype_str`` and
``HDUList.info()`` read the plain cards, so a CFHT MegaCam CCD of 2112x4644
int16 pixels was listed as ``(4644, 8) uint8``.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest
import torch

import torchfits
from torchfits._fits_structure import FitsStructureError, axis_count


def test_compressed_image_hdu_reports_image_shape_and_dtype(tmp_path) -> None:
    path = str(tmp_path / "rice.fits")
    image = torch.arange(30 * 50, dtype=torch.int16).reshape(30, 50)
    torchfits.write(path, image, compress="RICE_1", overwrite=True)

    with torchfits.open(path) as hdul:
        hdu = hdul[1]
        assert hdu.header["XTENSION"] == "IMAGE" and hdu.header["NAXIS1"] == 50
        assert hdu.shape_str == "(30, 50)"
        assert hdu.dtype_str == "int16"
        assert repr(hdu) == (
            "TensorHDU(name='', shape=(30, 50), dtype=int16, compression='RICE_1')"
        )
        buf = io.StringIO()
        hdul.info(buf)
    line = buf.getvalue().splitlines()[3]
    assert "(30, 50)" in line and "int16" in line, buf.getvalue()


def test_uncompressed_image_hdu_geometry_unchanged(tmp_path) -> None:
    path = str(tmp_path / "plain.fits")
    torchfits.write(path, torch.zeros(4, 6, 8, dtype=torch.float32), overwrite=True)
    with torchfits.open(path) as hdul:
        assert hdul[0].shape_str == "(4, 6, 8)"
        assert hdul[0].dtype_str == "float32"


HOSTILE_ZNAXIS = (
    Path(__file__).parent
    / "data"
    / "fuzz_regressions"
    / "fuzz-hostile-s2026120200092-12-comp_plio-open-hang.fits"
)


def test_axis_count_outside_fits_range_is_refused() -> None:
    assert axis_count("3") == 3
    for bad in (2**31, -1, 1000, "x", None):
        with pytest.raises(FitsStructureError):
            axis_count(bad, "ZNAXIS")


def test_hostile_axis_count_reports_unknown_shape() -> None:
    # ZNAXIS = 2**31 behind an unparsable XTENSION: repr() and `torchfits
    # info` looped over two billion header lookups (fuzz nightly 2026-12-02).
    with torchfits.open(str(HOSTILE_ZNAXIS)) as hdul:
        hdu = hdul[1]
        assert hdu.header.get("ZNAXIS") == 2**31
        assert hdu.shape_str == "unknown"
        assert "shape=unknown" in repr(hdu)


def test_hostile_axis_count_is_refused_before_looping(tmp_path) -> None:
    from torchfits._decoded import _decompressed_hdu
    from torchfits.cli.cmds_compress import _image_shape

    with pytest.raises(FitsStructureError):
        _image_shape({"NAXIS": 2**31, "BITPIX": 32})
    cards = [
        "ZIMAGE  =                    T".ljust(80),
        "ZBITPIX =                   32".ljust(80),
        f"ZNAXIS  = {2**31:20d}".ljust(80),
    ]
    with pytest.raises(FitsStructureError):
        _decompressed_hdu(tmp_path / "unused.fits", 1, cards)
