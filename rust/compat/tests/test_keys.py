"""Keywords with values of all types, long texts, comments and checksums."""

import random
import struct
import time
from ctypes import (
    byref,
    c_byte,
    c_double,
    c_float,
    c_int,
    c_long,
    c_longlong,
    c_short,
    c_ubyte,
    c_uint,
    c_ulong,
    c_ushort,
    c_void_p,
)

import pytest
from astropy.io import fits
from both import READONLY, READWRITE, Both, Differs, Out, Text, libraries
from test_cards import some_card, some_value
from test_files import image

TBYTE, TSBYTE, TLOGICAL, TSTRING, TUSHORT, TSHORT, TUINT, TINT, TULONG, TLONG = 11, 12, 14, 16, 20, 21, 30, 31, 40, 41
TFLOAT, TULONGLONG, TLONGLONG, TDOUBLE, TCOMPLEX, TDBLCOMPLEX = 42, 80, 81, 82, 83, 163
INTEGERS = {
    TBYTE: ("B", c_ubyte),
    TSBYTE: ("b", c_byte),
    TLOGICAL: ("i", c_int),
    TUSHORT: ("H", c_ushort),
    TSHORT: ("h", c_short),
    TUINT: ("I", c_uint),
    TINT: ("i", c_int),
    TULONG: ("Q", c_ulong),
    TLONG: ("q", c_long),
    TULONGLONG: ("Q", c_ulong),
    TLONGLONG: ("q", c_longlong),
}
REALS = {TFLOAT: ("f", c_float), TDOUBLE: ("d", c_double), TCOMPLEX: ("2f", c_float), TDBLCOMPLEX: ("2d", c_double)}
TYPES = INTEGERS | REALS
NAMES = """
    KEY1 KEY2 KEY3 key1 OBJECT LONGNAME9 LONGNAME9 A.B HIERARCH_ESO_ABC COMMENT HISTORY K*1 KEY# CONTINUE
    EIGHTCHR A_LONG_NAME_WITH_BLANKS_IN_IT A_NAME_THAT_LEAVES_ALMOST_NO_ROOM_FOR_A_VALUE_ON_THE_CARD_ABC BAD=NAME
""".split()


def header(*cards, data=b""):
    """The first HDU of a file, with these cards behind the usual ones."""
    axes = [f"NAXIS   = {1:20}", f"NAXIS1  = {len(data):20}"] if data else [f"NAXIS   = {0:20}"]
    first = ["SIMPLE  =                    T", f"BITPIX  = {8:20}", *axes]
    text = b"".join(card.ljust(80) for card in [*(card.encode() for card in first), *cards, b"END"])
    return text + b" " * (-len(text) % 2880) + data + bytes(-len(data) % 2880)


def some_name(chance):
    return chance.choice(NAMES).replace("_", " " if chance.random() < 0.5 else "_").encode()


def some_text(chance):
    if chance.random() < 0.3:
        return chance.choice([b"", b" ", b"&", b"a", b"abc&", b"'", b"''", b" a ", b"T", b"1.5"])
    letters = chance.choice(["abc ", "ab'", "a'& /", "abcdefgh"])
    return "".join(chance.choices(letters, k=chance.choice([5, 60, 67, 68, 69, 80, 140, 300]))).encode()


def some_comment(chance):
    if chance.random() < 0.5:
        return chance.choice([None, b"", b"&", b"&x", b"a comment", b"[m/s] a unit", b"caf\xe9\t!"])
    return "".join(chance.choices("abc /&'", k=chance.choice([10, 45, 46, 47, 48, 60, 94, 100, 200]))).encode()


def some_number(chance, code):
    """The bytes of a number, or of two."""
    kind, _ = TYPES[code]
    size = struct.calcsize(kind)
    if code in INTEGERS:
        return (chance.getrandbits(8 * size) >> chance.randrange(8 * size)).to_bytes(size, "little")
    if chance.random() < 0.1:
        return chance.randbytes(size)
    numbers = [chance.choice([0, 1.5, -2.25, chance.gauss(0, 1), 10 ** chance.uniform(-30, 30)]) for _ in kind[-2:]]
    return struct.pack(kind, *(numbers if len(kind) == 2 else numbers[:1]))


def change(both, chance):
    """Write or change something with one of the functions."""
    name, comment = some_name(chance), some_comment(chance)
    decimals = chance.randrange(-20, 20)
    code = chance.choice([*TYPES, TSTRING, 5])
    value = some_text(chance) if code in (TSTRING, 5) else some_number(chance, code)
    pair = struct.pack("2d", chance.gauss(0, 1), chance.gauss(0, 1e9))
    match chance.randrange(15):
        case 0:
            both.ffpky(code, name, value, comment)
        case 1 | 2 | 3:
            both.ffuky(code, name, value, comment)
        case 4:
            chance.choice([both.ffpkyd, both.ffukyd])(name, chance.gauss(0, 1e3), decimals, comment)
        case 5:
            chance.choice([both.ffpkym, both.ffukym])(name, pair, decimals, comment)
        case 6:
            chance.choice([both.ffpkyu, both.ffukyu])(name, comment)
        case 7 | 8 | 9:
            # With a name that is an error, CFITSIO may never return. To keep a comment, it reads the old text twice,
            # and complains twice when that has no closing quote.
            both.compares_messages = comment is not None and not comment.startswith(b"&")
            if b"=" not in name and len(name) < 60:
                chance.choice([both.ffpkls, both.ffukls, both.ffukls])(name, some_text(chance), comment)
            both.compares_messages = True
        case 10:
            chance.choice([both.ffpcom, both.ffphis])(some_text(chance))
        case 11:
            both.ffmkyj(name, chance.randrange(-(2**63), 2**63), comment)
        case 12:
            both.ffmkys(name, some_text(chance), comment)
        case 13:
            both.ffucrd(name, some_card(chance).replace(b"\0", b" "))
        case 14:
            both.ffdkey(name)


def look(both, chance):
    """Read something, which also changes where the next search begins."""
    name = some_name(chance)
    match chance.randrange(5):
        case 0:
            both.ffgkey(name, Text(71), Text(73), only_good=True)
        case 1:
            both.ffgkys(name, Text(71), Text(73), only_good=True)
        case 2:
            # Numbers that are too large for a type without a sign are not compared.
            code = chance.choice([code for code in TYPES if code not in (TULONG, TULONGLONG)])
            both.ffgky(code, name, Out(TYPES[code][1], 2), Text(73), only_good=True)
        case 3:
            count, _ = both.ffghsp(Out(c_int), Out(c_int))
            both.ffgkyn(chance.randrange(count + 1), Text(75), Text(71), Text(73), only_good=True)
        case 4:
            both.ffgrec(chance.randrange(4), Text())


def test_values_of_all_types(tmp_path):
    """Every kind of value, right or wrong, read as every type."""
    chance = random.Random(1)
    for _ in range(200):
        values = [some_value(chance) for _ in range(40)]
        cards = [b"KEY%d" % i + b"   = "[len(str(i)) :] + value + b" / a comment" for i, value in enumerate(values)]
        with Both(tmp_path, header(*(card[:80] for card in cards)), READONLY) as both:
            for i, value in enumerate(values):
                for code in [*TYPES, TSTRING]:
                    if not is_accident(value, code):
                        room = Text(71) if code == TSTRING else Out(TYPES[code][1], 2)
                        both.ffgky(code, f"KEY{i}", room, Text(73), only_good=True)
                both.ffgkey(f"KEY{i}", Text(71), Text(73), only_good=True)
            both.ffgky(5, "KEY1", Text(71), Text(73))


def is_accident(value, code):
    """Whether something depends on the compiler, or needs more room than CFITSIO has for a message."""
    if b"0x" in value or b"0X" in value or b"nan(" in value.lower():
        return True
    try:
        number = abs(float(value.strip(b"' ").upper().replace(b"D", b"E")))
    except ValueError:
        return code in (TULONG, TULONGLONG) and len(value) > 15
    return code in INTEGERS and (number in (2.0**63, 2.0**64) or (code in (TULONG, TULONGLONG) and number > 2.0**63))


@pytest.mark.parametrize("seed", range(60))
def test_changes(tmp_path, seed):
    """After the same changes, the files are equal."""
    chance = random.Random(seed)
    with Both(tmp_path, header(data=bytes(100)) + header()) as both:
        for _ in range(chance.choice([10, 40, 120])):
            chance.choice([change, change, look])(both, chance)


def test_new_header(tmp_path):
    """As long as a header grows, there are no data behind it."""
    chance = random.Random(1)
    with Both(tmp_path) as both:
        both.create()
        for start in range(0, 2880, 80):
            both.ffprec(header()[start : start + 80].replace(b"END", b"").strip() or b"COMMENT")
        for _ in range(200):
            chance.choice([change, look])(both, chance)


@pytest.mark.parametrize("seed", range(60))
def test_checksums(tmp_path, seed):
    """They are those of CFITSIO, also after changes, and astropy finds them right."""
    chance = random.Random(seed)
    old = [b"CHECKSUM= '0000000000000000'", b"DATASUM = '  12'", b"DATASUM =", b"CHECKSUM= 'abcdefghijklmnop' / old"]
    cards = chance.sample(old, chance.randrange(3)) + [b"KEY1    = 1"] * chance.choice([0, 29, 30, 31])
    data = chance.randbytes(chance.choice([0, 1, 2880, 5000, 100_000]))
    file = header(*cards, data=data)
    # Some files end before their data do. Then the rest is zero.
    missing = min(chance.choice([0, 0, 0, 1, 2879, 2880, 28800]), -(-len(data) // 2880) * 2880)
    both, is_late = Both(tmp_path, file[: len(file) - missing]), False
    for name in [*chance.choices(["ffpcks", "ffupck"], k=5), "ffpcks"]:
        both.ffuky(TINT, "KEY1", struct.pack("i", chance.randrange(2**31)), None)
        # The time goes into comments, so both libraries should see the same second.
        if time.time() % 1 > 0.9:
            time.sleep(0.15)
        second = int(time.time())
        both.call(name)
        is_late |= int(time.time()) != second
    is_right = both.status == 0
    try:
        both.close()
    except Differs:
        if is_late:
            pytest.skip("the clock went on between the two calls")
        raise
    # A DATASUM without a value is an error.
    assert is_right or b"DATASUM =" in cards
    with fits.open(tmp_path / "R" / "file.fits") as hdus:
        assert not is_right or (hdus[0].verify_checksum(), hdus[0].verify_datasum()) == (1, 1)


def test_checksum_without_data(tmp_path):
    """Nobody waits for a header that claims 10^15 bytes. CFITSIO reads them all."""
    path, handle, status = tmp_path / "file.fits", c_void_p(), c_int(0)
    path.write_bytes(header(b"", data=b"0")[:2880].replace(b"NAXIS1  = %20d" % 1, b"NAXIS1  = %20d" % 10**15))
    ours = libraries()[1].functions
    ours.ffdkopn(byref(handle), str(path).encode(), READWRITE, byref(status))
    ours.ffpcks(handle, byref(status))
    assert status.value == 0
    # The disk may have no room for that.
    ours.ffclos(handle, byref(status))
    ours.ffcmsg()


def test_a_long_text_after_a_look_behind_the_last_card(tmp_path):
    """To keep the comment, CFITSIO reads a card again, and it is an error when that one is not there."""
    both = Both(tmp_path, image(3, cards=[("NAME", 1, "a comment")]))
    [count, _] = both.ffghsp(Out(c_int), Out(c_int))
    for number in range(1, count + 5):
        for comment in ("&", None, "another"):
            both.ffgrec(number, Text(81), only_good=True)
            both.ffukls("NAME", f"text {number}", comment)
            assert both.status == (203 if number > count + 2 and comment != "another" else 0)
        # A search for what is not there leaves another place.
        both.ffgrec(number, Text(81), only_good=True)
        both.compares_messages = False
        both.ffdkey("NONE")
        both.compares_messages = True
        both.ffukls("NAME", f"text {number}", "&")
        assert both.status == 0
    both.close()
