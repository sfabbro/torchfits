"""A header finds a keyword whatever its letters are, and with ``HIERARCH`` or without.

``header.get("exptime")`` was None without a word, where ``read_keys``, the command line
and Astropy find the keyword.
"""

import copy
import pickle

import pytest
import torch

import torchfits
from torchfits.hdu import Header

_CARDS = {"EXPTIME": 300.0, "ESO DET GAIN": 1.5, "OBJECT": ("M31", "the target")}
_SPELLINGS = [
    ("EXPTIME", "exptime"),
    ("EXPTIME", " ExpTime "),
    ("EXPTIME", "HIERARCH EXPTIME"),
    ("ESO DET GAIN", "eso det gain"),
    ("ESO DET GAIN", "HIERARCH ESO DET GAIN"),
    ("ESO DET GAIN", "hierarch eso det gain"),
]


@pytest.fixture(params=["made", "read", "read, then changed"])
def header(request, tmp_path):
    if request.param == "made":
        return Header(_CARDS)
    torchfits.write(tmp_path / "a.fits", torch.ones(3, 3), header=_CARDS)
    header = torchfits.read_header(tmp_path / "a.fits")
    if request.param != "read":
        header["OTHER"] = 1
    return header


@pytest.mark.parametrize(("name", "asked"), _SPELLINGS)
def test_every_way_to_ask_finds_the_keyword(header, name, asked):
    value = _CARDS[name]
    assert header[asked] == header.get(asked) == header.get(asked, 0) == value
    assert asked in header
    assert header.card(asked) == header.card(name)
    assert header.comments(asked) == header.comments(name) == [""]
    assert header.setdefault(asked, "other") == value
    for same in (copy.copy(header), copy.deepcopy(header), Header(header)):
        assert same[asked] == value
    assert pickle.loads(pickle.dumps(header))[asked] == value


@pytest.mark.parametrize(("name", "asked"), _SPELLINGS)
def test_a_change_goes_to_the_card_that_is_there(header, name, asked):
    count = len(header.cards)
    header[asked] = 7
    assert (header[name], header.card(name).value) == (7, 7)
    header.update({asked: 8})
    header |= {asked: 9}
    assert (header[name], len(header.cards)) == (9, count)
    assert header.pop(asked) == 9
    assert name not in header and asked not in header
    assert header.pop(asked, None) is None
    header[asked] = 1
    assert header.cards[-1].key == name  # as the writers write it
    del header[asked]
    assert len(header.cards) == count - 1
    header.remove(asked, ignore_missing=True)
    with pytest.raises(KeyError):
        header.remove(asked)


def test_what_is_not_there_is_still_missing(header):
    for absent in ("EXPTIM", "HIERARCH", "ESO DET", "HIERARCH ", 5, None, ("A", 1)):
        assert absent not in header
        assert header.get(absent) is None
        assert header.get(absent, 3) == 3
    with pytest.raises(KeyError, match="EXPTIME"):
        header["EXPTIM"]
    with pytest.raises(KeyError):
        header[5]
    with pytest.raises(TypeError):
        header.get([])


def test_a_header_has_the_names_that_will_be_in_the_file(tmp_path):
    cards = [("exptime", 1.0, "s"), ("HIERARCH eso det gain", 2.0, ""), ("note", "x")]
    for given in (cards, dict((card[0], card[1]) for card in cards)):
        header = Header(given)
        assert list(header) == ["EXPTIME", "ESO DET GAIN", "NOTE"]
        torchfits.write(
            tmp_path / "b.fits", torch.ones(2, 2), header=header, overwrite=True
        )
        back = torchfits.read_header(tmp_path / "b.fits")
        assert {name: back[name] for name in header} == header
    header = Header()
    header.append(("exptime", 1.0))
    header.insert(0, ("Filter", "r"))
    assert [card.key for card in header.cards] == ["FILTER", "EXPTIME"]


def test_a_file_with_a_keyword_in_small_letters(tmp_path):
    path = tmp_path / "c.fits"
    torchfits.write(path, torch.ones(2, 2), header={"QQQQ": 1, "OTHER": 2})
    path.write_bytes(path.read_bytes().replace(b"QQQQ    =", b"qqqq    ="))
    header = torchfits.read_header(path)
    assert header["qqqq"] == header.get("qqqq") == 1
    header["qqqq"] = 5
    assert header["qqqq"] == 5
    assert [card.value for card in header.cards if card.key.upper() == "QQQQ"] == [5]
