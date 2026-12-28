"""Keywords of files that exist. A new value has nothing of the old one, whatever kinds of values both are."""

import fitsio
import numpy as np
import pytest
from astropy.io import fits

from torchfits import _native

# A text that is too long for its card goes on in more of them, and so does a comment.
VALUES = [
    "a short text",
    "",
    "x" * 68,
    "it's " * 14 + "end",
    "long " * 50 + "end",
    "not the end &",
    5,
    -2.5,
    True,
    None,
]
COMMENTS = ["", "a comment", "a comment that has no room in the card of most of these texts"]
NAMES = ["NOTE", "ESO DET NOTE"]


def new_file(path, name, value, comment):
    cards = [("BEFORE", "a text", ""), (name, value, comment), ("AFTER", 1, "")]
    _native.write_file(str(path), [{"data": np.arange(9, dtype="i2"), "header": {}, "_cards": cards}], replace=True)


def cards_of(path):
    """All cards but the one that says that texts can go on in the next card, which stays when none does any more."""
    text = _native.read_header_string(str(path), 0)
    cards = [text[at : at + 80] for at in range(0, len(text), 80)]
    return [card for card in cards if not card.startswith("LONGSTRN")]


def read_all(path, name):
    """The value of a keyword for torchfits, Astropy and CFITSIO."""
    ours = {}
    _native.parse_header(_native.read_header_string(str(path), 0), tuple, ours)
    ours = {name.removeprefix("HIERARCH "): value for name, value in ours.items()}
    others = fits.getheader(path)[name], fitsio.read_header(str(path))[name]
    return [None if isinstance(value, fits.card.Undefined) else value for value in (ours[name], *others)]


@pytest.mark.parametrize("name", NAMES)
def test_a_value_of_any_kind_follows_any_other(tmp_path, name):
    old, new = tmp_path / "old.fits", tmp_path / "new.fits"
    for value in VALUES:
        for comment in COMMENTS:
            new_file(new, name, value, comment)
            assert read_all(new, name) == [value] * 3
            for old_value in VALUES:
                new_file(old, name, old_value, "an old comment" if comment else "")
                _native.write_cards(str(old), 0, [(name, value, comment)])
                assert cards_of(old) == cards_of(new), (old_value, comment)
        # Without a new comment, the old one stays.
        new_file(new, name, value, "a comment")
        for old_value in ("long " * 50 + "end", 5, None):
            new_file(old, name, old_value, "a comment")
            _native.write_cards(str(old), 0, [(name, value)])
            assert cards_of(old) == cards_of(new), old_value


def write_cards(path, *cards):
    start = ["SIMPLE  =                    T", "BITPIX  =                    8", "NAXIS   =                    0"]
    path.write_bytes("".join(f"{card:80}" for card in [*start, *cards, "END"]).ljust(2880).encode())


@pytest.mark.parametrize("value", ["5", "'another text'", "'another &'", ""])
def test_what_followed_an_old_value_goes_with_it(tmp_path, value):
    """Readers take a card with the name CONTINUE for a part of any text before it."""
    path = tmp_path / "a.fits"
    for new in ("a new text", 6, None):
        write_cards(path, "BEFORE  = 'a text'", f"NOTE    = {value}", "CONTINUE  'one'", "CONTINUE  ''", "AFTER   = 1")
        _native.write_cards(str(path), 0, [("NOTE", new)])
        for name, wanted in (("BEFORE", "a text"), ("NOTE", new), ("AFTER", 1)):
            assert read_all(path, name) == [wanted] * 3
        _native.delete_key(str(path), 0, "NOTE")
        assert [card[:30].rstrip() for card in cards_of(path)[3:-1]] == ["BEFORE  = 'a text'", "AFTER   = 1"]


def test_of_equal_names_the_first_one_changes(tmp_path):
    """It is the one that readers show, also if another keyword between them has changed before."""
    path = tmp_path / "a.fits"
    write_cards(path, "KEY     = 1", "MIDDLE  = 2", "KEY     = 3")
    _native.write_cards(str(path), 0, [("MIDDLE", 4), ("KEY", 5)])
    assert read_all(path, "KEY")[:2] == [5, 5]
    assert [card[10:].strip() for card in cards_of(path)[3:-1]] == ["5", "4", "3"]
