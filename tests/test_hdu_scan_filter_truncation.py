"""An HDU selector does not hide a truncated HDU header after it.

``cut.fits`` is a complete primary plus the first 120 bytes of an IMAGE
extension header. Counting its HDUs reports the cut at byte 5760 whether the
name is ``cut.fits`` or ``cut.fits[0]``.
"""

from __future__ import annotations

import pytest
import torch

import torchfits
import torchfits._C as C
import torchfits._core as core


def _block(cards: list[str], data: bytes = b"") -> bytes:
    text = b"".join(c.encode("ascii").ljust(80) for c in [*cards, "END"])
    text += b" " * (-len(text) % 2880)
    return text + data + b"\0" * (-len(data) % 2880)


@pytest.fixture()
def cut(tmp_path):
    primary = _block(
        [
            "SIMPLE  =                    T",
            "BITPIX  =                    8",
            "NAXIS   =                    1",
            "NAXIS1  =                    4",
            "EXTEND  =                    T",
        ],
        b"\x01\x02\x03\x04",
    )
    extension = _block(
        [
            "XTENSION= 'IMAGE   '",
            "BITPIX  =                   16",
            "NAXIS   =                    1",
            "NAXIS1  =                    8",
            "PCOUNT  =                    0",
            "GCOUNT  =                    1",
            "EXTNAME = 'SCI     '",
        ]
    )
    path = tmp_path / "cut.fits"
    path.write_bytes(primary + extension[:120])
    return str(path)


@pytest.mark.parametrize("suffix", ["", "[0]"])
def test_selector_and_whole_file_agree_on_truncation(cut, suffix):
    name = cut + suffix
    with pytest.raises(RuntimeError, match="at byte 5760"):
        core.read_num_hdus(name)
    with pytest.raises(RuntimeError, match="at byte 5760"):
        C.FITSFile(name, 0).get_num_hdus()
    assert torchfits.read(name).tolist() == [1, 2, 3, 4]


def test_complete_file_through_selectors_and_filters(tmp_path):
    path = str(tmp_path / "mef.fits")
    torchfits.write(path, [torch.zeros(4, 4), torch.ones(3, 3)])
    for name in (path, path + "[1]", path + "[1][1:2,1:2]"):
        assert core.read_num_hdus(name) == 2
        assert C.FITSFile(name, 0).get_num_hdus() == 2


@pytest.mark.parametrize("suffix", ["", "[0]", "[1]"])
def test_metadata_num_hdus_checks_truncation_through_any_selector(tmp_path, suffix):
    # FitsReader::num_hdus seeked to start_hdu + num_hdus - 1 for the truncation
    # check, which for a selector past the primary is beyond the last HDU, so
    # Metadata("cut.fits[1]").num_hdus() answered 2 instead of reporting the cut.
    image = _block(
        [
            "SIMPLE  =                    T",
            "BITPIX  =                    8",
            "NAXIS   =                    0",
            "EXTEND  =                    T",
        ]
    )
    ext = [
        "XTENSION= 'IMAGE   '",
        "BITPIX  =                    8",
        "NAXIS   =                    1",
        "NAXIS1  =                    4",
        "PCOUNT  =                    0",
        "GCOUNT  =                    1",
    ]
    path = tmp_path / "cut2.fits"
    path.write_bytes(image + _block(ext, b"\x01\x02\x03\x04") + _block(ext)[:120])
    with pytest.raises(RuntimeError, match="at byte 8640"):
        core.Metadata(str(path) + suffix).num_hdus()
