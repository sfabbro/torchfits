"""Every value read_header produces can be written back.

read_header yields None (undefined), complex and integers beyond 64 bits for
legal cards; the native writers used to refuse them, so
write(path, data, header=read_header(src)) failed on valid files.
"""

from __future__ import annotations

import pytest
import torch

import torchfits

VALUES = {
    "UNDEF": None,
    "CPLX": complex(1.5, -2.0),
    "ICPLX": complex(1, 2),
    "BIGINT": 2**70,
    "NEGBIG": -(2**80) - 7,
    "PLAIN": 42,
}


def _write(kind, path, header):
    if kind == "image":
        torchfits.write(path, torch.zeros(2, 2), header=header, overwrite=True)
    elif kind == "compressed":
        torchfits.write(
            path, torch.zeros(4, 4), header=header, overwrite=True, compress="GZIP_1"
        )
    elif kind == "mef":
        torchfits.write(
            path,
            [torch.zeros(1, 1), {"data": torch.ones(2, 2), "header": header}],
            overwrite=True,
        )
    else:
        torchfits.write(path, {"A": torch.arange(3)}, header=header, overwrite=True)


@pytest.mark.parametrize("kind", ["image", "compressed", "mef", "table"])
def test_read_header_values_write_back(tmp_path, kind):
    path = str(tmp_path / f"{kind}.fits")
    hdr = torchfits.Header([(k, v, f"c-{k}") for k, v in VALUES.items()])
    _write(kind, path, hdr)
    hdu = 0 if kind == "image" else 1
    got = torchfits.read_header(path, hdu)
    for key, value in VALUES.items():
        assert key in got, key
        assert got[key] == value, key
        assert type(got[key]) is type(value), key

    again = str(tmp_path / "again.fits")
    _write(kind, again, got)
    back = torchfits.read_header(again, hdu)
    for key, value in VALUES.items():
        assert back[key] == value, key


@pytest.mark.parametrize("kind", ["image", "compressed", "mef", "table"])
@pytest.mark.parametrize("name", ["KEY", "ESO D", "ESO INS SOMETHING LONGER NAME "])
@pytest.mark.parametrize("unit", ["x", "it's ", "''", "a &"])
def test_texts_of_any_length_come_back_whole(tmp_path, kind, name, unit):
    """A quote takes two characters in a card, and HIERARCH takes its own. CFITSIO cut
    off what had no room for that, and wrote a text that ends with ``&`` twice."""
    texts = {f"{name}{i}": (unit * i)[:i].rstrip() for i in range(150)}
    path = str(tmp_path / "texts.fits")
    _write(kind, path, torchfits.Header(texts))
    hdu = 0 if kind == "image" else 1
    got = torchfits.read_header(path, hdu)
    assert {key: got[key] for key in texts} == texts

    _write(kind, path, {})
    torchfits.update_header(path, texts, hdu=hdu)
    got = torchfits.read_header(path, hdu)
    assert {key: got[key] for key in texts} == texts


def test_a_name_that_leaves_no_room_for_a_text_is_an_error(tmp_path):
    path = tmp_path / "texts.fits"
    name = "N" * 60
    torchfits.write(path, torch.zeros(2), header={name: "short"})
    assert torchfits.read_header(path)[name] == "short"
    with pytest.raises(ValueError, match="no room for a text of 20 characters"):
        torchfits.write(path, torch.zeros(2), header={name: "x" * 20}, overwrite=True)
    assert torchfits.read_header(path)[name] == "short"
