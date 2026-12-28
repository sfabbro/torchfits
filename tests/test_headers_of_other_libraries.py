"""``header=`` takes a header of Astropy or fitsio, with its comments and its history."""

import warnings

import numpy as np
import pytest
import torch

import torchfits
from torchfits.hdu import Header, HDUList, TensorHDU

fits = pytest.importorskip("astropy.io.fits")

_CARDS = [
    ("OBJECT", "M31", "the target"),
    ("EXPTIME", 300.5, "[s] exposure"),
    ("NCOMBINE", 7, ""),
    ("GOOD", True, "a flag"),
    ("NOTHING", None, "no value"),
    ("ESO DET GAIN", 1.5, "of the detector"),
    ("LONG", "x" * 100, "goes on in the next card"),
    ("HISTORY", "one", ""),
    ("HISTORY", "two", ""),
    ("COMMENT", "a word", ""),
    ("LAST", -3, ""),
]


def _of_astropy():
    header = fits.Header()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # that a long keyword becomes a HIERARCH card
        for card in _CARDS:
            header.append(card, end=True)
    return header


def _cards(header):
    own = {card[0] for card in _CARDS}
    return [
        tuple(card)
        for card in header.cards
        if card[0] in own and "FITS (" not in str(card[1]) and "376" not in str(card[1])
    ]


def _image(path, header):
    torchfits.write(path, torch.ones(3, 3), header=header, overwrite=True)
    return torchfits.read_header(path)


def _compressed(path, header):
    torchfits.write(
        path, torch.ones(3, 3), header=header, overwrite=True, compress=True
    )
    return torchfits.read_header(path, 1)


def _table(path, header):
    torchfits.table.write(path, {"A": np.arange(3)}, header=header, overwrite=True)
    return torchfits.read_header(path, 1)


def _image_hdu(path, header):
    HDUList([TensorHDU(torch.ones(3, 3), header=header)]).write(path, overwrite=True)
    return torchfits.read_header(path)


def _table_hdu(path, header):
    hdu = torchfits.TableHDU({"A": torch.arange(3)}, header=header)
    HDUList([TensorHDU(torch.ones(2, 2)), hdu]).write(path, overwrite=True)
    return torchfits.read_header(path, 1)


def _replaced(path, header):
    torchfits.write(path, torch.zeros(3, 3), overwrite=True)
    torchfits.replace_hdu(path, 0, torch.ones(3, 3), header=header)
    return torchfits.read_header(path)


def _inserted(path, header):
    torchfits.write(path, torch.zeros(3, 3), overwrite=True)
    torchfits.insert_hdu(path, torch.ones(3, 3), index=1, header=header)
    return torchfits.read_header(path, 1)


def _in_parts(path, header):
    with torchfits.image.writer(
        path, (3, 3), torch.float32, header=header, overwrite=True
    ) as writer:
        writer.write(torch.ones(3, 3))
    return torchfits.read_header(path)


def _table_in_parts(path, header):
    with torchfits.table.writer(path, header=header, overwrite=True) as writer:
        writer.write({"A": np.arange(3)})
    return torchfits.read_header(path, 1)


@pytest.mark.parametrize(
    "write",
    [
        _image,
        _compressed,
        _table,
        _image_hdu,
        _table_hdu,
        _replaced,
        _inserted,
        _in_parts,
        _table_in_parts,
    ],
)
@pytest.mark.parametrize("as_list", [False, True])
def test_every_writer_takes_a_header_of_astropy(tmp_path, write, as_list):
    header = _of_astropy()
    given = list(header.cards) if as_list else header
    assert _cards(write(tmp_path / "a.fits", given)) == _CARDS


def test_the_file_of_astropy_and_ours_have_the_same_cards(tmp_path):
    header = _of_astropy()
    header.insert(3, ("", "a line without a keyword"))
    fits.writeto(tmp_path / "theirs.fits", np.ones((3, 3), "f4"), header)
    theirs = fits.getheader(tmp_path / "theirs.fits")
    ours = _image(tmp_path / "ours.fits", theirs)
    again = fits.getheader(tmp_path / "ours.fits")
    names = [name for name, _, _ in _CARDS] + [""]
    for name in names:
        assert str(again[name]).endswith(str(theirs[name]))  # COMMENT has more
        assert again.comments[name] == theirs.comments[name]
    assert ours["BITPIX"] == -32
    assert ours.cards.count(("NAXIS1", 3, "length of data axis 1")) <= 1


def test_a_header_of_wcs(tmp_path):
    wcs = pytest.importorskip("astropy.wcs").WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [10, 41]
    header = wcs.to_header()
    back = _image(tmp_path / "a.fits", header)
    assert (back["CTYPE1"], back["CRVAL2"]) == ("RA---TAN", 41.0)
    assert back.card("CRVAL2").comment == header.comments["CRVAL2"]


def test_a_card_with_a_field_of_its_own(tmp_path):
    # Astropy calls such a card "DP1.AXIS.1", with the value 1.0.
    header = fits.Header([fits.Card.fromstring("DP1     = 'AXIS.1: 1'")])
    assert header.cards[0].keyword == "DP1.AXIS.1"
    assert _image(tmp_path / "a.fits", header)["DP1"] == "AXIS.1: 1"


def test_update_and_append_take_them_too():
    header = Header({"OBJECT": ("M33", "another one"), "OWN": 1})
    header.update(_of_astropy())
    assert header.card("OBJECT") == ("OBJECT", "M31", "the target")
    assert header.get_history() == ["one", "two"]
    header.append(fits.Card("ONE", 1, "a card"))
    assert header.cards[-1] == ("ONE", 1, "a card")
    assert header["OWN"] == 1


def test_a_header_of_fitsio(tmp_path):
    fitsio = pytest.importorskip("fitsio")
    header = fitsio.FITSHDR()
    for name, value, comment in _CARDS:
        if name != "NOTHING":
            header.add_record({"name": name, "value": value, "comment": comment})
    expected = [card for card in _CARDS if card[0] != "NOTHING"]
    assert _cards(_image(tmp_path / "a.fits", header)) == expected
    # And one that fitsio has read.
    fitsio.write(str(tmp_path / "b.fits"), np.ones((3, 3), "f4"), header=header)
    read = fitsio.read_header(str(tmp_path / "b.fits"))
    back = _image(tmp_path / "c.fits", read)
    assert back.card("OBJECT") == ("OBJECT", "M31", "the target")
    assert back.get_history() == ["one", "two"]
    assert (back["GOOD"], back["EXPTIME"], back["LONG"]) == (True, 300.5, "x" * 100)


@pytest.mark.parametrize("wrong", ["OBJECT", 5, (x for x in "ab"), np.arange(3)])
def test_what_is_no_header_is_named(tmp_path, wrong):
    with pytest.raises(TypeError, match="expected a Header, a dict, a list of cards"):
        Header(wrong)
    with pytest.raises(TypeError, match="keyword, value, comment"):
        Header([5])


_WRITERS = [_image, _compressed, _table, _image_hdu, _table_hdu, _replaced, _inserted]


@pytest.mark.parametrize("write", [*_WRITERS, _in_parts, _table_in_parts])
def test_comments_stay_between_the_same_keywords(tmp_path, write):
    # Many archives put titles between the keywords: HST a blank card, SDSS a COMMENT.
    # The writers wrote these behind all others, so that no title was in its place.
    cards = [
        ("", "              / DATA DESCRIPTION", ""),
        ("OBJECT", "M31", ""),
        ("", "=== the exposure", ""),
        ("COMMENT", "=== EXPOSURE ===", ""),
        ("EXPTIME", 300.5, "[s]"),
        ("HISTORY", "began", ""),
        ("NCOMBINE", 7, ""),
        ("HISTORY", "ended", ""),
        ("HISTORY", "l" * 100, ""),
        ("LAST", 1, ""),
        ("COMMENT", "the end", ""),
    ]
    back = write(tmp_path / "a.fits", Header(cards)).cards
    first = next(at for at, card in enumerate(back) if "DESCRIPTION" in str(card[1]))
    halves = [("HISTORY", "l" * 72, ""), ("HISTORY", "l" * 28, "")]
    assert [tuple(card) for card in back[first : first + 12]] == [
        *cards[:8],
        *halves,
        *cards[9:],
    ]
    # And again, from what was read.
    again = write(tmp_path / "b.fits", Header(back)).cards
    assert [tuple(card) for card in again if card[0] in ("COMMENT", "HISTORY", "")] == [
        tuple(card) for card in back if card[0] in ("COMMENT", "HISTORY", "")
    ]
