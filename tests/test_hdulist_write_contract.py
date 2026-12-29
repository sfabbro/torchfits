"""``HDUList.write`` follows the same path contract as ``torchfits.write``.

It used to call the raw HDU writer directly: an existing file with
``overwrite=False`` surfaced CFITSIO's RuntimeError instead of
FileExistsError, and a ``!``-prefixed path let CFITSIO clobber the file.
"""

from __future__ import annotations

import os

import pytest
import torch

import torchfits


def _hdul():
    return torchfits.HDUList([torchfits.TensorHDU(torch.arange(6.0).reshape(2, 3))])


def test_existing_file_without_overwrite_raises_file_exists(tmp_path):
    target = tmp_path / "out.fits"
    target.write_bytes(b"keep me")
    with pytest.raises(FileExistsError):
        _hdul().write(str(target))
    assert target.read_bytes() == b"keep me"


def test_bang_prefix_does_not_clobber(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    victim = tmp_path / "victim.fits"
    victim.write_bytes(b"keep me")
    with pytest.raises(ValueError, match="clobber"):
        _hdul().write("!victim.fits")
    assert victim.read_bytes() == b"keep me"


def test_overwrite_replaces_and_roundtrips(tmp_path):
    target = tmp_path / "out.fits"
    target.write_bytes(b"old")
    _hdul().write(os.fspath(target), overwrite=True)
    assert torch.equal(torchfits.read(str(target)), torch.arange(6.0).reshape(2, 3))


def test_rewrite_open_file_onto_itself(tmp_path):
    target = tmp_path / "self.fits"
    torchfits.write(str(target), torch.arange(4.0), overwrite=True)
    with torchfits.open(str(target)) as hdul:
        hdul.write(str(target), overwrite=True)
    assert torch.equal(torchfits.read(str(target)), torch.arange(4.0))


@pytest.mark.parametrize("dtype, zero", [(torch.int16, 2**40), (torch.float32, 100)])
def test_file_backed_image_rewrites_preserve_scaling(tmp_path, dtype, zero):
    from torchfits.cli.main import main

    source = tmp_path / "scaled.fits"
    copy = tmp_path / "copy.fits"
    packed = tmp_path / "packed.fits.fz"
    unpacked = tmp_path / "unpacked.fits"
    pixels = torch.arange(1, 257, dtype=dtype).reshape(16, 16)
    cards = {"BSCALE": 2.0, "BZERO": zero}
    if dtype == torch.int16:
        pixels[0, 0] = -32768
        cards["BLANK"] = -32768
    torchfits.write(source, pixels, header=cards)
    with torchfits.open(source) as hdul:
        hdul.write(str(copy))
    assert main(["compress", str(source), str(packed)]) == 0
    assert main(["decompress", str(packed), str(unpacked)]) == 0
    split = tmp_path / "split"
    assert (
        main(
            [
                "decompress",
                "--split",
                "hdu",
                "--hdu",
                "1",
                "--out-dir",
                str(split),
                str(packed),
            ]
        )
        == 0
    )
    [split_image] = split.glob("*.fits")

    for path, hdu in [(copy, 0), (packed, 1), (unpacked, 0), (split_image, 0)]:
        restored = torchfits.read(path, hdu=hdu, raw_scale=True)
        assert restored.dtype == pixels.dtype
        assert torch.equal(restored, pixels)
        header = torchfits.read_header(path, hdu)
        for key, value in cards.items():
            assert header[key] == value


def _header_only(**cards):
    return torchfits.TensorHDU(header=torchfits.Header(cards))


def test_header_only_hdus_write_as_naxis_zero(tmp_path):
    # TensorHDU(header=...) with no data used to fail with "No file handle
    # available": the writer tried to read pixels from a file it never had.
    target = str(tmp_path / "meta.fits")
    hdul = torchfits.HDUList(
        [
            _header_only(OBJECT="M31"),
            torchfits.TensorHDU(torch.ones(2, 3)),
            _header_only(EXTNAME="META", NFRAMES=4),
        ]
    )
    torchfits.write(target, hdul, overwrite=True, checksum=True)
    primary = torchfits.read_header(target, 0)
    assert primary["NAXIS"] == 0 and primary["OBJECT"] == "M31"
    meta = torchfits.read_header(target, "META")
    assert meta["XTENSION"] == "IMAGE" and meta["NAXIS"] == 0
    assert meta["NFRAMES"] == 4
    assert torchfits.read_num_hdus(target) == 3
    assert torchfits.verify_checksums(target)
    assert torch.equal(torchfits.read(target, hdu=1), torch.ones(2, 3))


def test_header_only_hdu_in_a_plain_list_and_compressed_write(tmp_path):
    target = str(tmp_path / "list.fits")
    torchfits.write(
        target,
        [_header_only(OBJECT="M31"), torchfits.TensorHDU(torch.ones(2, 2))],
        overwrite=True,
    )
    assert torchfits.read_header(target, 0)["OBJECT"] == "M31"
    assert torch.equal(torchfits.read(target, hdu=1), torch.ones(2, 2))

    packed = str(tmp_path / "packed.fits")
    torchfits.write(
        packed,
        torchfits.HDUList(
            [_header_only(OBJECT="M31"), torchfits.TensorHDU(torch.ones(64, 64))]
        ),
        overwrite=True,
        compress=True,
    )
    assert torchfits.read_header(packed, 0)["OBJECT"] == "M31"
    assert torch.equal(torchfits.read(packed, hdu=1), torch.ones(64, 64))


def test_header_only_hdu_declaring_axes_is_refused(tmp_path):
    target = tmp_path / "bad.fits"
    hdul = torchfits.HDUList([_header_only(NAXIS=2, NAXIS1=3, NAXIS2=3)])
    with pytest.raises(ValueError, match="no data but its header declares NAXIS"):
        torchfits.write(str(target), hdul)
    assert not target.exists()


def test_an_extension_without_data_stays_one(tmp_path):
    """It became an image with one axis of length 0, for compressed files."""
    source, copy = str(tmp_path / "source.fits"), str(tmp_path / "copy.fits")
    pixels = torch.arange(6.0).reshape(2, 3)
    torchfits.write(
        source,
        [_header_only(), _header_only(EXTNAME="META"), torchfits.TensorHDU(pixels)],
    )
    for compress in (False, True):
        torchfits.write(copy, torchfits.open(source), overwrite=True, compress=compress)
        meta = torchfits.read_header(copy, "META")
        assert meta["NAXIS"] == 0 and "NAXIS1" not in meta
        assert torch.equal(torchfits.read(copy), pixels)


def _axes(path):
    with torchfits.open(path) as hdul:
        return [(h.header["NAXIS"], h.header.get("NAXIS1")) for h in hdul]


@pytest.mark.parametrize("header", [None, {"OBSERVER": "x"}])
def test_an_hdu_without_axes_of_a_file_is_written_without_axes(tmp_path, header):
    """The usual primary was written as NAXIS = 1, NAXIS1 = 0."""
    source, target = str(tmp_path / "in.fits"), str(tmp_path / "out.fits")
    torchfits.HDUList(
        [
            _header_only(OBJECT="M31"),
            torchfits.TensorHDU(torch.ones(2, 3)),
            _header_only(EXTNAME="NOTES"),
            torchfits.TensorHDU(torch.empty(0), header={"EXTNAME": "NONE"}),
        ]
    ).write(source)
    axes = [(0, None), (2, 3), (0, None), (1, 0)]
    assert _axes(source) == axes
    with torchfits.open(source) as hdul:
        torchfits.write(target, hdul, header=header)
        assert _axes(target) == axes
        torchfits.insert_hdu(target, hdul[2], 1)
    assert _axes(target) == [axes[0], axes[2], *axes[1:]]
    assert torchfits.read_header(target, 0)["OBJECT"] == "M31"
    assert torchfits.read_header(target, "NOTES")["NAXIS"] == 0


def test_an_extension_without_axes_beside_a_compressed_image(tmp_path):
    source, target = str(tmp_path / "in.fits"), str(tmp_path / "out.fits")
    torchfits.HDUList(
        [_header_only(OBJECT="M31"), _header_only(EXTNAME="NOTES")]
    ).write(source)
    with torchfits.open(source) as hdul:
        torchfits.write(target, hdul, compress=True)
    assert torchfits.read_header(target, "NOTES")["EXTNAME"] == "NOTES"
