"""The header of a compressed image or table is the one that it had before.

In the file, it is that of a ``BINTABLE``, where ``NAXIS1`` is the width of a row. Who
sized the image from it (a WCS, a cutout planner) got that table's axes, while ``read()``
returned the image. ``decompress=False`` gives the cards that are in the file.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits

USER = {
    "OBJECT": "M31",
    "CTYPE1": "RA---TAN",
    "CTYPE2": "DEC--TAN",
    "CRPIX1": 35.5,
    "CRPIX2": 45.5,
    "CRVAL1": 10.68,
    "CRVAL2": 41.27,
    "CD1_1": -5.0e-5,
    "CD2_2": 5.0e-5,
}


def _write(path, data, *, compress, header=None):
    torchfits.write(
        str(path),
        data,
        header={**USER, **(header or {})},
        compress=compress,
        overwrite=True,
    )
    return str(path)


@pytest.mark.parametrize(
    ("dtype", "bitpix"), [(torch.float32, -32), (torch.int16, 16), (torch.int32, 32)]
)
def test_compressed_image_reads_its_own_header(tmp_path, dtype, bitpix):
    data = (torch.arange(90 * 70) % 1000).to(dtype).reshape(90, 70)
    packed = _write(tmp_path / "c.fits", data, compress="RICE_1")
    plain = _write(tmp_path / "p.fits", data, compress=False)

    stored = torchfits.read_header(packed, 1, decompress=False)
    assert stored["XTENSION"] == "BINTABLE" and stored["ZIMAGE"] is True

    header = torchfits.read_header(packed, 1)
    assert header["XTENSION"] == "IMAGE"
    assert header["BITPIX"] == bitpix
    assert (header["NAXIS"], header["NAXIS1"], header["NAXIS2"]) == (2, 70, 90)
    assert (header["PCOUNT"], header["GCOUNT"]) == (0, 1)
    assert tuple(header[f"NAXIS{i}"] for i in (2, 1)) == tuple(
        torchfits.read(packed, 1).shape
    )
    leaked = [
        k
        for k in header
        if k in ("ZIMAGE", "ZCMPTYPE", "ZBITPIX", "ZNAXIS", "TFIELDS", "THEAP")
        or k.startswith(("ZTILE", "ZNAME", "ZVAL", "TTYPE", "TFORM", "ZNAXIS"))
    ]
    assert leaked == []
    assert header.get("EXTNAME") is None  # the default COMPRESSED_IMAGE name
    # Same image cards as the uncompressed write of the same data.
    reference = torchfits.read_header(plain, 0)
    for key in (*USER, "BITPIX", "NAXIS", "NAXIS1", "NAXIS2"):
        assert header[key] == reference[key], key
    # The first cards are the mandatory image keywords, in order.
    assert [c.key for c in header.cards[:6]] == [
        "XTENSION",
        "BITPIX",
        "NAXIS",
        "NAXIS1",
        "NAXIS2",
        "PCOUNT",
    ]


def test_every_way_gives_the_same_header(tmp_path):
    data = torch.arange(90 * 70, dtype=torch.int16).reshape(90, 70)
    path = _write(tmp_path / "c.fits", data, compress="RICE_1")
    header = torchfits.read_header(path, 1)
    _, of_read = torchfits.read(path, 1, return_header=True)
    _, of_long_way = torchfits.read(path, 1, return_header=True, raw_scale=True)
    with torchfits.open(path) as hdul:
        of_open = hdul[1].header
        assert "RICE_1" in repr(hdul[1])
    for other in (of_read, of_long_way, of_open):
        assert dict(other) == dict(header) and other.cards == header.cards
    keys = ["BITPIX", "NAXIS1", "NAXIS2", "OBJECT"]
    assert torchfits.read_keys(path, keys, hdu=1) == {key: header[key] for key in keys}
    assert torchfits.read_shape(path, 1) == (header["BITPIX"], (90, 70))
    with pytest.raises(torchfits.KeywordNotFoundError, match="ZCMPTYPE"):
        torchfits.read_keys(path, ["ZCMPTYPE"], hdu=1)


def test_a_compressed_table_reads_its_own_header(tmp_path):
    table = {"a": np.arange(100, dtype=np.int32), "b": np.arange(100.0)}
    header = {"OBJECT": ("M31", "the target"), "TUNIT2": "Jy"}
    plain, packed = str(tmp_path / "p.fits"), str(tmp_path / "c.fits")
    torchfits.table.write(plain, table, header=header)
    torchfits.table.write(packed, table, header=header, compress=True)
    expected = torchfits.read_header(plain, 1)
    assert "ZTABLE" in torchfits.read_header(packed, 1, decompress=False)
    with torchfits.open(packed) as hdul:
        headers = [torchfits.read_header(packed, 1), hdul[1].header]
    headers.append(torchfits.table.read_torch(packed, return_header=True)[1])
    for got in headers:
        assert dict(got) == dict(expected)
    keys = ["NAXIS1", "NAXIS2", "TFORM1", "TUNIT2"]
    found = torchfits.read_keys(packed, keys, hdu=1)
    assert found == {key: expected[key] for key in keys}


def test_the_wcs_of_a_compressed_image_has_the_size_of_the_image(tmp_path):
    wcs = pytest.importorskip("astropy.wcs")
    data = torch.zeros((90, 70), dtype=torch.float32)
    path = _write(tmp_path / "c.fits", data, compress="GZIP_1")
    assert wcs.WCS(torchfits.read_header(path, 1)).array_shape == (90, 70)


def _patched(tmp_path, changes):
    """A compressed image with other cards in its header."""
    data = torch.arange(300, dtype=torch.int16)
    path = tmp_path / "c.fits"
    user = {"EXTNAME": "SCI", "HISTORY": "kept", "FILLER1": 0, "FILLER2": 0}
    torchfits.write(str(path), data, header=user, compress="RICE_1")
    content = path.read_bytes()
    for old, new in changes.items():
        at = content.index(old.encode(), 2880)
        assert (at - 2880) % 80 == 0
        content = content[:at] + new.ljust(80).encode() + content[at + 80 :]
    path.write_bytes(content)
    return str(path)


def test_user_extname_and_checksums_are_kept(tmp_path):
    cards = {
        "FILLER1": "ZHECKSUM= 'image-sum'          / HDU checksum",
        "FILLER2": "ZDATASUM= '42      '           / data unit checksum",
    }
    path = _patched(tmp_path, cards)
    torchfits.write_checksums(path, 1)
    stored = torchfits.read_header(path, 1, decompress=False)
    assert stored["CHECKSUM"] != "image-sum" and stored["ZHECKSUM"] == "image-sum"
    header = torchfits.read_header(path, 1)
    assert header["EXTNAME"] == "SCI"
    assert (header["CHECKSUM"], header["DATASUM"]) == ("image-sum", "42")
    assert header.get_history() == ["kept"]
    assert (header["BITPIX"], header["NAXIS"], header["NAXIS1"]) == (16, 1, 300)
    assert "ZHECKSUM" not in header and "ZVAL1" not in header


def test_the_scale_that_counts_is_the_one_that_is_shown(tmp_path):
    # Of a repeated card, the first one counts for a compressed image, and the last one
    # for others. So the header that says nothing about tiles has only that one.
    cards = {"FILLER1": "BSCALE  =                  2.0", "FILLER2": "BSCALE  = 3.0"}
    path = _patched(tmp_path, cards)
    pixels, header = torchfits.read(path, 1, return_header=True)
    assert pixels[:3].tolist() == [0.0, 2.0, 4.0]
    assert header["BSCALE"] == 2.0 and len(header.comments("BSCALE")) == 1
    out = str(tmp_path / "out.fits")
    with torchfits.open(path) as hdul:
        torchfits.write(out, torchfits.HDUList([hdul[1]]), compress=False)
    assert torch.equal(torchfits.read(out), pixels)


def test_other_hdus_are_unaffected(tmp_path):
    data = torch.zeros((4, 5), dtype=torch.float32)
    plain = _write(tmp_path / "p.fits", data, compress=False)
    packed = _write(tmp_path / "c.fits", data, compress="GZIP_1")
    assert dict(torchfits.read_header(plain, 0, decompress=False)) == dict(
        torchfits.read_header(plain, 0)
    )
    # The empty primary in front of a compressed image.
    assert dict(torchfits.read_header(packed, 0, decompress=False)) == dict(
        torchfits.read_header(packed, 0)
    )


def test_a_damaged_header_of_a_compressed_table(tmp_path):
    path = tmp_path / "c.fits"
    torchfits.table.write(str(path), {"a": np.arange(100)}, compress=True)
    path.write_bytes(path.read_bytes().replace(b"ZFORM1  =", b"ZFORM7  ="))
    path = str(path)
    why = "header of HDU 1 is damaged .*missing ZFORM1.*decompress=False"
    with pytest.raises(ValueError, match=why):
        torchfits.read_header(path, 1)
    with pytest.raises(ValueError, match=why):
        torchfits.read_keys(path, ["NAXIS1"], hdu=1)
    stored = torchfits.read_header(path, 1, decompress=False)
    assert stored["ZTABLE"] is True and "ZFORM7" in stored
    # The other HDUs are there, and this one shows what is in the file.
    with torchfits.open(path) as hdul:
        assert len(hdul) == 2
        assert dict(hdul[1].header) == dict(stored)


def test_decompress_and_inherit_compose(tmp_path):
    data = torch.ones((6, 8), dtype=torch.float32)
    path = str(tmp_path / "c.fits")
    torchfits.write(
        path, data, header={"INHERIT": True}, compress="RICE_1", overwrite=True
    )
    header = torchfits.read_header(path, 1, inherit=True)
    assert header["XTENSION"] == "IMAGE" and header["NAXIS1"] == 8
