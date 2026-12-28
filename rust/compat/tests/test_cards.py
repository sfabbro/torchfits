"""Cards, values and TFORM, which need no file."""

import random
import re
from ctypes import c_char, c_double, c_int, c_long

import pytest
from both import Both, Out, Text

NAMES = "SIMPLE NAXIS1 TTYPE12 END COMMENT HISTORY CONTINUE HIERARCH A-B_C date-obs x LONGNAME9 A.B K=".split()
HOSTILE = [bytes([c]) for c in b"''''    ==//()\t&\x7f\x80\xff+-.0159EDTFedx,"]
VALUES = """
    T F 'text' '' ' ' 'it''s' '12' 'T' '1.5D3 ' 12 -3 +7 007 1.5 -1.5E3 1.5D-3 1e5 1d5 .5 5. . - + 1.5E 1E+ 12abc 0x1F
    (1,2) (1.5,-2D3) (1 9223372036854775807 9223372036854775808 -9223372036854775808 -9223372036854775809
    18446744073709551615 18446744073709551616 99999999999999999999999999 1E308 1E309 -1E400 1E-307 1E-308 1E-400 1D-320
    3.5E38 1E-46 0E999 -0 -0.0 NAN -INF infinity INDEF 1.7976931348623157E308 2.2250738585072014E-308
    0.1000000000000000055511151231257827021181583404541015625D0 1.5D3D4 2147483648. -2147483649 4294967296
""".split()


@pytest.fixture
def both():
    return Both()


def some_text(chance, most):
    """Characters that mean something in a card, in any order."""
    return b"".join(chance.choice(HOSTILE) for _ in range(chance.randrange(most)))


def some_name(chance):
    if chance.random() < 0.7:
        return " ".join(chance.choices(NAMES, k=chance.choice([1, 1, 1, 2, 3]))).encode()
    return some_text(chance, 80).replace(b"=", b"")


def some_value(chance):
    if chance.random() < 0.6:
        return chance.choice(VALUES).encode()
    if chance.random() < 0.5:
        return b"'" + some_text(chance, 75) + b"'"
    return some_text(chance, 75)


def some_card(chance):
    name = some_name(chance)
    if chance.random() < 0.7:
        name = name[:8].ljust(8)
    parts = [name, chance.choice([b"= ", b"=", b" = ", b""]), b" " * chance.randrange(20)]
    parts += [some_value(chance), chance.choice([b" / ", b"/", b" ", b""]), some_text(chance, 60)]
    card = b"".join(parts)
    return card if chance.random() < 0.02 else card[: chance.choice([80, 80, 80, chance.randrange(81)])]


def test_parse(both):
    chance = random.Random(1)
    for _ in range(60_000):
        both.ffpsvc(some_card(chance), Text(71), Text(73))
    both.ffpsvc(b"KEY     = 'value' / comment", Text(71), None)


def test_make(both):
    chance = random.Random(2)
    for _ in range(60_000):
        name, value, comment = some_name(chance), some_value(chance), some_text(chance, 90)
        # What an error leaves in the card means nothing.
        both.ffmkky(name, value, chance.choice([comment, b"", None]), Text(81), only_good=True)


def test_kinds_and_numbers(both):
    chance = random.Random(3)
    for value in VALUES:
        both.ffdtyp(value, Out(c_char))
        if not value.startswith("0x"):
            both.ffc2dd(value, Out(c_double))
    for _ in range(60_000):
        value = some_value(chance)
        both.ffdtyp(value, Out(c_char))
        if b"0x" not in value:  # hexadecimal numbers, which FITS does not have
            both.ffc2dd(value, Out(c_double))


def test_numbered_names(both):
    for root in ["TTYPE", "TTYPE  ", "A", "", " ", "LONGNAME", "LONGERNAME"]:
        for number in [0, 1, 99, 999, 1000, 12345678, 2**31 - 1, -1]:
            both.ffkeyn(root, number, Text(75))


def is_beyond_reason(tform):
    """Whether the width of a field needs more than 8 bytes. C leaves open what becomes of it."""
    width = re.match(rb"\s*\+?([0-9.]+([ED][+-]?[0-9]+)?)", tform.strip(b" ")[1:].upper().replace(b"D", b"E", 1))
    try:
        return width is not None and float(width[1]) >= 2**63
    except ValueError:
        return False


def test_formats(both):
    chance = random.Random(4)
    binary = [Out(c_int), Out(c_long), Out(c_long)]
    ascii_ = [Out(c_int), Out(c_long), Out(c_int)]
    parts = [*"LXBSIUJVKWEDCMAPQZ(). -+0123456789e\xff\t", "10", "PE", "QJ", "PA(", "9223372036854775808", "10.3", ".7"]
    for _ in range(100_000):
        tform = "".join(chance.choices(parts, k=chance.choice([1, 2, 3, 4, 5, 40]))).encode("latin-1")
        both.ffbnfm(tform, *binary)
        if not is_beyond_reason(tform):
            both.ffasfm(tform, *ascii_, only_good=True)
    for width in range(1, 30):
        for decimals in range(30):
            for letter in "AIFED":
                both.ffasfm(f"{letter}{width}.{decimals}", *ascii_, only_good=True)
    both.ffbnfm("5E", None, None, None)
    both.ffasfm("F8.3", None, None, None)
