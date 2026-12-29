"""Blank cards, comments, and keywords in small letters in every way to write them."""

import importlib

import numpy as np
import pytest
import torch

import torchfits
from torchfits import image
from torchfits.cli.main import main

fits = importlib.import_module("astropy.io.fits")

CARDS = [
    ("A", 1),
    ("", "a blank card about B"),
    ("COMMENT", "about B"),
    ("B", 2),
    ("HISTORY", "one"),
    ("", "and one about C"),
    ("C", 3),
    ("COMMENT", "the last"),
]


def keys_and_values(header):
    """Without the two comments of every new file, which name the standard."""
    mine = {"A", "B", "C", "COMMENT", "HISTORY", ""}
    cards = [(card[0], str(card[1])) for card in header.cards if card[0] in mine]
    of_the_file = "'Astronomy", "and Astrophysics',"
    return [card for card in cards if not any(text in card[1] for text in of_the_file)]


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "a.fits")


@pytest.fixture
def header(path):
    fits.PrimaryHDU(np.zeros((8, 8), "i2"), fits.Header(CARDS)).writeto(path)
    return torchfits.read_header(path)


PIXELS = torch.zeros((8, 8), dtype=torch.int16)


def stream(path, header, **options):
    with image.writer(
        path, shape=(8, 8), dtype=torch.int16, header=header, overwrite=True, **options
    ) as out:
        for row in PIXELS:
            out.write(row[None])


WRITERS = {
    "write": lambda path, header: torchfits.write(
        path, PIXELS, header=header, overwrite=True
    ),
    "compressed": lambda path, header: torchfits.write(
        path, PIXELS, header=header, overwrite=True, compress="RICE_1"
    ),
    "writer": stream,
    "compressed writer": lambda path, header: stream(path, header, compress="RICE_1"),
    "HDUList": lambda path, header: torchfits.HDUList(
        [torchfits.TensorHDU(PIXELS, header=header)]
    ).write(path, overwrite=True),
}


@pytest.mark.parametrize("writer", WRITERS)
def test_comments_and_blank_cards_stay_where_they_are(tmp_path, header, writer):
    """The writer of compressed images in parts put them behind all keywords."""
    want = [(key, str(value)) for key, value in CARDS]
    assert keys_and_values(header) == want
    new = str(tmp_path / "new.fits")
    WRITERS[writer](new, header)
    with fits.open(new) as hdul:
        assert keys_and_values(hdul[-1].header) == want
    with fits.open(new, disable_image_compression=True) as hdul:
        assert keys_and_values(hdul[-1].header) == want
    assert keys_and_values(torchfits.read_header(new, None)) == want


def test_blank_cards_of_two_headers():
    """Those of the other header went away, except for the first, which took the place
    of another one."""
    one = torchfits.Header([("C", 1, ""), ("", "mine", "")])
    other = torchfits.Header(
        [("A", 1, ""), ("", "b1", ""), ("B", 2, ""), ("", "b2", "")]
    )
    one.update(other)
    cards = [(card[0], card[1]) for card in one.cards]
    assert cards == [("C", 1), ("", "mine"), ("A", 1), ("", "b1"), ("B", 2), ("", "b2")]
    one[""] = "one more"
    assert one.cards[-1][:2] == ("", "one more")
    assert one[""] == "mine"
    assert len(one.cards) == 7


@pytest.fixture
def in_small_letters(path):
    """A file whose keywords are not what the standard asks for."""
    cards = {"EXPTIME": 60.0, "OBJECT": "M31", "HIERARCH ESO DET X": 3}
    fits.PrimaryHDU(np.zeros((2, 2), "f4"), fits.Header(cards)).writeto(path)
    with open(path, "rb") as file:
        data = file.read().replace(b"EXPTIME ", b"exptime ")
    with open(path, "wb") as file:
        file.write(data.replace(b"ESO DET X", b"eso det x"))
    return path


def test_every_reader_finds_a_keyword_in_small_letters(in_small_letters):
    path = in_small_letters
    header = torchfits.read_header(path)
    assert torchfits.read_keys(path, ["EXPTIME"]) == {"EXPTIME": 60.0}
    for key in ("EXPTIME", "exptime", "Exptime"):
        assert header[key] == header.get(key) == 60.0
        assert key in header
    for key in ("ESO DET X", "eso det x", "HIERARCH ESO DET X"):
        assert header[key] == 3
    assert header.get("NOPE") is None and "NOPE" not in header
    with pytest.raises(KeyError):
        header["NOPE"]
    with torchfits.open(path) as hdul:
        assert hdul[0].header["EXPTIME"] == 60.0


def test_changes_of_a_keyword_in_small_letters(in_small_letters):
    """There is one card for it before and after."""
    path = in_small_letters

    def cards():
        header = fits.getheader(path, ignore_missing_simple=True)
        return [(k, v) for k, v in header.items() if k.upper().startswith("EXP")]

    torchfits.update_header(path, {"EXPTIME": 3.0})
    assert cards() == [("EXPTIME", 3.0)]
    header = torchfits.read_header(path)
    header["exptime"] = 4.0
    assert [card[1] for card in header.cards if card[0].upper() == "EXPTIME"] == [4.0]
    del header["EXPTIME"]
    assert "exptime" not in header
    torchfits.update_header(path, rename={"exptime": "EXPOSURE"})
    assert cards() == [("EXPOSURE", 3.0)]
    torchfits.update_header(path, delete=["exposure"])
    assert cards() == []


def test_a_header_in_small_letters_goes_into_another_file(in_small_letters, tmp_path):
    new = str(tmp_path / "new.fits")
    header = torchfits.read_header(in_small_letters)
    torchfits.write(new, torch.zeros(2, 2), header=header)
    assert fits.getheader(new)["EXPTIME"] == 60.0


def test_an_hdu_without_pixels_stays_one(tmp_path):
    """NAXIS = 0 became NAXIS = 1 with NAXIS1 = 0."""
    old, new = str(tmp_path / "old.fits"), str(tmp_path / "new.fits")
    first = fits.PrimaryHDU(header=fits.Header([("OBJECT", "M31"), ("COMMENT", "x")]))
    second = fits.ImageHDU(np.ones((3, 3), "f4"), name="SCI")
    fits.HDUList([first, second]).writeto(old)

    def axes():
        with fits.open(new) as hdul:
            assert hdul[0].header["OBJECT"] == "M31"
            assert hdul[1].name == "SCI"
            return [hdu.header["NAXIS"] for hdu in hdul]

    with torchfits.open(old) as hdul:
        hdul.write(new)
        assert axes() == [0, 2]
        torchfits.write(new, hdul, overwrite=True)
        assert axes() == [0, 2]
        torchfits.write(new, hdul, overwrite=True, compress=True)
        assert axes() == [0, 2]
    # And the command line.
    packed = str(tmp_path / "packed.fits.fz")
    assert main(["compress", old, "-o", packed]) == 0
    (tmp_path / "new.fits").unlink()
    assert main(["decompress", packed, "-o", new]) in (0, None)
    assert axes() == [0, 2]


def test_an_empty_tensor_has_an_axis(tmp_path):
    new = str(tmp_path / "new.fits")
    hdus = [torchfits.TensorHDU(torch.zeros(0)), torchfits.TensorHDU(torch.zeros(2))]
    torchfits.HDUList(hdus).write(new)
    assert [fits.getheader(new, i)["NAXIS"] for i in (0, 1)] == [1, 1]
