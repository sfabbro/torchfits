"""What may follow a file name: an extension and the section of an image.

Everything else that CFITSIO's extended file names can ask for raises a
``ValueError`` that names the option to use, from every reader and before the
file is opened. Editors take the name of a file, and ``hdu=``.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

import torchfits
from torchfits.cli.main import main as cli_main

IMAGE = torch.arange(200, dtype=torch.float32).reshape(10, 20)


@pytest.fixture()
def mef(tmp_path, monkeypatch):
    """An image, a table CAT (5 rows) and an image SCI; the name is relative."""
    monkeypatch.chdir(tmp_path)
    torchfits.write("a.fits", IMAGE)
    torchfits.insert_hdu("a.fits", {"X": np.arange(5, dtype=np.int32)}, 1)
    torchfits.insert_hdu("a.fits", IMAGE * 2, 2)
    torchfits.update_header("a.fits", {"EXTNAME": "CAT"}, hdu=1)
    torchfits.update_header("a.fits", {"EXTNAME": "SCI"}, hdu=2)
    return "a.fits"


@pytest.mark.parametrize(
    ("suffix", "expected"),
    [
        ("[1:5,2:3]", IMAGE[1:3, :5]),
        ("[2][1:5,2:3]", 2 * IMAGE[1:3, :5]),
        ("[SCI][1:5,2:3]", 2 * IMAGE[1:3, :5]),
        ("[SCI,1][*,-*]", 2 * IMAGE.flip(0)),
        ("[1:20:2,*]", IMAGE[:, ::2]),
    ],
)
def test_sections_of_images(mef, suffix, expected):
    assert torch.equal(torchfits.read_tensor(mef + suffix), expected)
    header = torchfits.read_header(mef + suffix)
    assert (header["NAXIS2"], header["NAXIS1"]) == tuple(expected.shape)


READERS = {
    "read": torchfits.read,
    "read_tensor": torchfits.read_tensor,
    "read_batch": lambda name: torchfits.read_batch([name]),
    "read_subset": lambda name: torchfits.read_subset(name, 0, 0, 0, 2, 2),
    "read_header": torchfits.read_header,
    "read_shape": torchfits.read_shape,
    "read_num_hdus": torchfits.read_num_hdus,
    "open": torchfits.open,
    "verify_checksums": torchfits.verify_checksums,
    "table.read": lambda name: torchfits.table.read(name, hdu=1),
    "table.read_torch": lambda name: torchfits.table.read_torch(name, hdu=1),
    "table.scan": lambda name: list(torchfits.table.scan(name, hdu=1)),
    "table.schema": lambda name: torchfits.table.schema(name, hdu=1),
}
EDITORS = {
    "update_header": lambda name: torchfits.update_header(name, {"K": 1}),
    "write_checksums": torchfits.write_checksums,
    "write_subset": lambda name: torchfits.write_subset(name, IMAGE, 0, (0, 0)),
    "insert_hdu": lambda name: torchfits.insert_hdu(name, IMAGE, 1),
    "delete_hdu": lambda name: torchfits.delete_hdu(name, 1),
    "table.append_rows": lambda name: torchfits.table.append_rows(name, {"X": [1]}),
}


@pytest.mark.parametrize(
    ("suffix", "hint"),
    [
        ("[1][X > 3]", "where="),
        ("[CAT][X > 3 && X < 9]", "where="),
        ("[1][-X > -3]", "where="),
        ("[CAT][1:X]", "where="),
        ("[1][gtifilter()]", "where="),
        ("[1][col X]", "columns="),
        ("[1][bin X]", "histogramdd"),
        ("[pix X + 1]", "read_subset"),
        ("[CAT;X(3)]", "rows="),
        ("[compress R]", "compress="),
        ("(copy.fits)[1]", "torchfits copy"),
        ("+2[1:5,2:3]", r"\[2\]"),
        ("[b8,10:10]", "numpy.fromfile"),
        ("[1#]", "hdu="),
        ("[1][2]", "one extension and one section"),
    ],
)
def test_a_filter_names_its_replacement(mef, suffix, hint):
    before = open(mef, "rb").read()
    for reader in READERS.values():
        with pytest.raises(ValueError, match=hint):
            reader(mef + suffix)
        # A name with a filter is refused as such when there is no file, too.
        with pytest.raises(ValueError, match=hint):
            reader("missing.fits" + suffix)
    for editor in EDITORS.values():
        with pytest.raises(ValueError):
            editor(mef + suffix)
    assert os.listdir() == [mef]
    assert open(mef, "rb").read() == before


@pytest.mark.parametrize("suffix", ["[1][1:3]", "[CAT][1:3,1:1]"])
def test_a_section_needs_an_image(mef, suffix):
    # CFITSIO evaluates "1:3" as an expression that selects rows.
    for reader in READERS.values():
        with pytest.raises((ValueError, RuntimeError), match="row_slice="):
            reader(mef + suffix)
    torchfits.table.write("t.fits", {"X": np.arange(5)})
    with pytest.raises(ValueError, match="row_slice="):
        torchfits.table.read("t.fits[1:3]")


def test_an_edit_takes_no_section(mef):
    # 1.4 edited a copy in memory and reported success.
    before = open(mef, "rb").read()
    for editor in EDITORS.values():
        with pytest.raises((ValueError, FileNotFoundError)):
            editor(mef + "[1:5,2:3]")
    assert open(mef, "rb").read() == before


@pytest.mark.parametrize("magic", [b"\0i\0m\0h\0d\0r", b"imhv2"])
def test_iraf_images_are_refused(tmp_path, monkeypatch, magic):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "y.imh").write_bytes(magic + b"\0" * 4000)
    for name in ("y.imh", "y.imh[0]"):
        for reader in READERS.values():
            with pytest.raises(ValueError, match="IRAF images are not read"):
                reader(name)


def test_a_fits_file_may_be_called_imh(tmp_path):
    path = str(tmp_path / "x.imh")
    torchfits.write(path, IMAGE)
    assert torch.equal(torchfits.read(path), IMAGE)


def test_the_command_line_shows_the_replacement(mef, capsys):
    assert cli_main(["table", mef + "[1][X > 3]"]) != 0
    assert "where=" in capsys.readouterr().err
