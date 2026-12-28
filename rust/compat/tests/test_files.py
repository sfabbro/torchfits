"""Files, HDUs and headers: real files, odd ones, and ones that change."""

import ctypes
import gzip
import os
import random
from ctypes import byref, c_char_p, c_int, c_longlong, c_ulong, c_void_p, cast, string_at
from pathlib import Path

import pytest
from both import READONLY, READWRITE, Both, Out, Text, libraries

TREE = Path(os.environ["CFITSIO_TREE"])
REAL = sorted(TREE.glob("*.fit*"))
if "TORCHFITS_DATA" in os.environ:
    DATA = Path(os.environ["TORCHFITS_DATA"])
    REAL += sorted([*DATA.glob("*/*.fits"), *DATA.glob("*/*.fits.fz")])


def look(both, cards=True):
    """Compare everything that the current HDU shows."""
    both.ffghdn(Out(c_int))
    both.ffghdt(Out(c_int))
    both.ffghadll(Out(c_longlong), Out(c_longlong), Out(c_longlong))
    both.fits_is_compressed_image()
    both.members()
    both.ffgiprll(9, Out(c_int), Out(c_int), Out(c_longlong, 9), only_good=True)
    [count, _] = both.ffghsp(Out(c_int), Out(c_int))
    for number in range(count + 3 if cards else 0):
        both.ffgrec(number, Text(81))


@pytest.mark.parametrize("path", REAL, ids=lambda path: f"{path.parent.name}-{path.name}")
def test_real_files(tmp_path, path):
    with Both() as both:
        both.paths = [path, path]
        both.open(READONLY)
        [count] = both.ffthdu(Out(c_int))
        for number in range(1, min(count, 60) + 2):
            both.ffmahd(number, None)
            look(both, cards=number < 5)
        both.ffmahd(1, Out(c_int))
        look(both)


def card(name, value, comment=""):
    text = f"{name:<8}= {value:>20}" + (f" / {comment}" if comment else "")
    return text.ljust(80)[:80]


def header(*cards):
    """Whole blocks of a header, from cards or from (name, value) pairs."""
    text = "".join(line.ljust(80)[:80] if isinstance(line, str) else card(*line) for line in [*cards, "END"])
    return text.encode("latin-1").ljust(-(-len(text) // 2880) * 2880)


def padded(data, fill=b"\0"):
    return data.ljust(-(-len(data) // 2880) * 2880, fill)


def image(*axes, bitpix=16, primary=True, cards=(), data=None):
    first = [("SIMPLE", "T")] if primary else ["XTENSION= 'IMAGE   '"]
    first += [("BITPIX", bitpix), ("NAXIS", len(axes))]
    first += [(f"NAXIS{i + 1}", axis) for i, axis in enumerate(axes)]
    first += [] if primary else [("PCOUNT", 0), ("GCOUNT", 1)]
    size = abs(bitpix) // 8
    for axis in axes:
        size *= axis
    size = size if axes else 0
    if data is None:
        data = bytes(i % 251 for i in range(size))
    return header(*first, *cards) + padded(data)


def table(rows=5, columns=("J", "3E", "PB(9)"), heap=40, cards=(), theap=None):
    """A binary table with numbers from a pattern, and descriptors that point into its heap."""
    widths = [{"J": 4, "3E": 12, "PB(9)": 8, "7A": 7, "1QE": 16, "12X": 2}[form] for form in columns]
    lines = ["XTENSION= 'BINTABLE'", ("BITPIX", 8), ("NAXIS", 2), ("NAXIS1", sum(widths)), ("NAXIS2", rows)]
    lines += [("PCOUNT", heap), ("GCOUNT", 1), ("TFIELDS", len(columns))]
    for i, form in enumerate(columns, 1):
        lines += [f"TTYPE{i}  = 'column{i}'", f"TFORM{i}  = '{form}'"]
    data = b""
    for row in range(rows):
        for form in columns:
            if form.startswith("P"):
                data += (row % 5).to_bytes(4) + (row * 5 % max(heap, 1)).to_bytes(4)
            elif form.startswith("1Q"):
                data += (row % 3).to_bytes(8) + (row * 5 % max(heap, 1)).to_bytes(8)
            else:
                width = {"J": 4, "3E": 12, "7A": 7, "12X": 2}[form]
                data += bytes((row * 7 + i) % 256 for i in range(width))
    return header(*lines, *cards) + padded(data + bytes(i % 256 for i in range(heap)))


def ascii_table(rows=4, cards=()):
    lines = ["XTENSION= 'TABLE   '", ("BITPIX", 8), ("NAXIS", 2), ("NAXIS1", 12), ("NAXIS2", rows), ("PCOUNT", 0)]
    lines += [("GCOUNT", 1), ("TFIELDS", 2), "TTYPE1  = 'a'", ("TBCOL1", 1), "TFORM1  = 'I5'", "TTYPE2  = 'b'"]
    lines += [("TBCOL2", 7), "TFORM2  = 'F6.2'"]
    data = "".join(f"{row:5} {row * 1.5:6.2f}" for row in range(rows)).encode()
    return header(*lines, *cards) + padded(data, b" ")


FILE = image(3, 5) + table() + ascii_table() + image(40, 50, bitpix=-32, primary=False) + table(300, heap=3000)


def test_create(tmp_path):
    for count in [0, 1, 4, 34, 35, 36, 37, 70, 71, 72, 73]:
        folder = tmp_path / str(count)
        both = Both(folder)
        both.create()
        both.members()
        both.ffghdt(Out(c_int))
        both.ffghsp(Out(c_int), Out(c_int))
        lines = [("SIMPLE", "T"), ("BITPIX", 8), ("NAXIS", 0)] + [(f"KEY{i}", i) for i in range(count)]
        for line in lines[:count]:
            both.ffprec(card(*line).strip())
            both.ffghsp(Out(c_int), Out(c_int))
        both.members()
        both.ffgrec(count + 1, Text(81))
        both.close()


def test_headers_that_grow(tmp_path):
    """One card at a time in the first HDU, over the edges of blocks, with four HDUs behind it."""
    with Both(tmp_path, FILE) as both:
        for number in range(80):
            both.ffprec(card(f"KEY{number}", number, "one more"))
            both.members()
        both.ffthdu(Out(c_int))
        for number in range(1, 6):
            both.ffmahd(number, Out(c_int))
            look(both)
        for number in range(0, 80, 3):
            both.ffdkey(f"KEY{number}")
            both.ffghsp(Out(c_int), Out(c_int))


CARDS = [
    "key1    = 5",
    "KEY2    = 'text' / with a comment",
    "COMMENT a comment = 1",
    "HISTORY",
    "",
    " " * 80,
    "HIERARCH ESO DET CHIP = 5 / long",
    "LONGNAME9 = 'free format'",
    "TAB\tKEY = 5",
    "NON\xe9 = 1",
    "A B     = 1",
    "WITH    = 'a\x01control\xff'",
    "CONTIN  = 'begins &'",
    "CONTINUE  'goes on &' / and",
    "CONTINUE  'ends'",
    "x" * 80,
    "EXTNAME = 'NAME    '",
    "EXTVER  =                    3",
    "HDUNAME = 'other'",
    "BLANK   =                   -1",
]
NAMES = "KEY1 KEY2 key2 COMMENT HISTORY CONTIN CONTINUE NAXIS* NAXIS# T* ?EY1 HIERARCH ABSENT EXTNAME BLANK".split()
NAMES += ["", "HIERARCH ESO DET CHIP", "ESO DET CHIP", "eso det chip", "*", "KEY#", "LONGNAME9", "K*1", " KEY1 "]


@pytest.mark.parametrize("seed", range(40))
def test_random_changes(tmp_path, seed):
    chance = random.Random(seed)
    with Both(tmp_path, FILE) as both:
        for _ in range(150):
            change(both, chance)
        both.members()


def change(both, chance):
    [start, data, end] = both.ffghadll(Out(c_longlong), Out(c_longlong), Out(c_longlong))
    match chance.randrange(18):
        case 0 | 1:
            both.ffmahd(chance.randrange(0, 8), Out(c_int), only_good=True)
        case 2 | 3 | 4:
            both.ffprec(chance.choice(CARDS))
        case 5:
            both.ffdkey(chance.choice(NAMES[:7] + ["KEY#"]))
        case 6 | 7:
            both.ffgkey(chance.choice(NAMES), Text(71), Text(73), only_good=True)
        case 8:
            # A card that is not there would leave CFITSIO's place behind the header, and the next search says so.
            [count, _] = both.ffghsp(Out(c_int), Out(c_int))
            both.ffgrec(chance.randrange(count + 2), Text(81))
        case 9 | 10:
            if end > data:
                at = chance.randrange(data, end)
                length = min(chance.choice([1, 80, 2880, 5000, 20000]), end - at)
                both.ffmbyt(at, 0)
                both.ffgbyt(length, Out(ctypes.c_char, length), only_good=True)
        case 11:
            if end > data:
                at = chance.randrange(data, end)
                length = min(chance.choice([1, 80, 2880, 5000, 20000]), end - at)
                both.ffmbyt(at, 0)
                both.ffpbyt(length, chance.randbytes(length))
        case 12:
            if chance.random() < 0.5:
                both.ffiblk(chance.randrange(2), chance.randrange(2))
            elif end - data > 5000:
                both.ffshft(data + 200, 3000, chance.choice([-200, -7, 5, 1000]))
        case 13:
            chance.choice([both.ffrdef, both.ffflus])()
            both.members()
        case 14:
            both.ffthdu(Out(c_int))
        case 15:
            name = chance.choice(["name", "NAME", "other", "absent"])
            both.ffmnhd(chance.choice([-1, 0, 1, 2]), name, chance.choice([0, 0, 1, 3]))
        case 16:
            both.ffhdef(chance.choice([0, 5, 40]))
        case 17:
            both.ffmbyt(start, 0)
            both.ffcsum((end - start) // 2880, Out(c_ulong, start=c_ulong(chance.choice([0, 5, 2**32 - 1]))))
    both.ffghdn(Out(c_int))
    both.ffghsp(Out(c_int), Out(c_int))


@pytest.mark.parametrize("place", [0, 1])
@pytest.mark.parametrize("number", range(1, 6))
def test_blocks_between_hdus(tmp_path, number, place):
    for count in [0, 1, 2, 5, 400]:
        with Both(tmp_path, FILE) as both:
            both.ffthdu(Out(c_int))
            both.ffmahd(number, Out(c_int))
            both.ffprec("KEY     = 1")
            both.ffiblk(count, place)
            both.members()
            both.ffprec("OTHER   = 2")
            for other in [5, number, 1, 4]:
                both.ffmahd(other, Out(c_int), only_good=True)
                look(both)


@pytest.mark.parametrize("groups", [-10_000, -(2**58), -(2**60)])
def test_no_blocks_before_the_file(tmp_path, groups):
    """A damaged header can claim less than no data. CFITSIO moves nothing then."""
    content = image(3, primary=False).replace(b"GCOUNT  =                    1", b"GCOUNT  = %20d" % groups)
    with Both(tmp_path, image(3, 5) + content + image(300, primary=False)) as both:
        both.ffmahd(2, Out(c_int))
        both.ffiblk(1, 1)


CUT_FILE = image(3, 5) + table(7, heap=30) + image(300, primary=False)


def edges(size):
    """Every length near the end of a card or a block, and some others."""
    near = {block + i for block in range(0, size + 1, 2880) for i in (-2, -1, 0, 1, 2, 79, 80, 81, 1000)}
    return sorted(length for length in near if 0 <= length <= size)


@pytest.mark.parametrize("mode", [READONLY, READWRITE])
@pytest.mark.parametrize("tail", [b"", b"\0", b"\n", b"x", b" " * 100, b"\0" * 2880, b"junk" * 720, b"SIMPLE  " * 720])
def test_cut_files(tmp_path, mode, tail):
    content = CUT_FILE
    lengths = [len(content)] if tail else edges(len(content))
    if mode == READONLY:
        # When a header ends in its first cards, CFITSIO's status depends on a number that it never set.
        starts = [i for i in range(0, len(content), 2880) if content[i : i + 6] in (b"SIMPLE", b"XTENSI")]
        lengths = [length for length in lengths if not any(80 <= length - start < 640 for start in starts)]
    for length in lengths:
        both = Both(tmp_path, content[:length] + tail, mode)
        if both.handles[0]:
            both.ffthdu(Out(c_int), only_good=True)
            for number in [1, 2, 3, 4, 1, 3]:
                both.ffmahd(number, Out(c_int), only_good=True)
                look(both)
                [_, data, end] = both.ffghadll(Out(c_longlong), Out(c_longlong), Out(c_longlong))
                for at, count in [(data, 30), (data, end - data), (length - 1, 1), (length - 1, 2), (length, 1)]:
                    # In a file that is cut and can be written, CFITSIO does not even read the bytes of the last block
                    # that are there. We do.
                    last = length // 2880 * 2880
                    is_odd = mode == READWRITE and last < at + count and (at >= last or length <= last + 1)
                    if count > 0 and data <= at < end and not is_odd:
                        both.ffmbyt(at, 0)
                        if both.status == 0:
                            both.ffgbyt(count, Out(ctypes.c_char, count), only_good=True)
        both.close()


ODD = {
    "simple false": header(("SIMPLE", "F"), ("BITPIX", 8), ("NAXIS", 0)),
    "simple number": header(("SIMPLE", 1), ("BITPIX", 8), ("NAXIS", 0)),
    "groups": header(
        ("SIMPLE", "T"),
        ("BITPIX", 16),
        ("NAXIS", 3),
        ("NAXIS1", 0),
        ("NAXIS2", 4),
        ("NAXIS3", 5),
        ("GROUPS", "T"),
        ("PCOUNT", 3),
        ("GCOUNT", 7),
        ("BSCALE", 2),
    )
    + padded(bytes(7 * 23 * 2)),
    "no groups": header(("SIMPLE", "T"), ("BITPIX", 16), ("NAXIS", 2), ("NAXIS1", 0), ("NAXIS2", 4), ("GROUPS", "F")),
    "bad groups": header(("SIMPLE", "T"), ("BITPIX", 8), ("NAXIS", 2), ("NAXIS1", 0), ("NAXIS2", 4), ("GROUPS", "'x'")),
    "scaled": image(3, cards=[("BSCALE", "2.5D0"), ("BZERO", 32768), ("BLANK", -5), ("BSCALE", 3)]),
    "bad scale": image(
        3, cards=[("BSCALE", "'x'"), ("BZERO", "1.x"), ("BLANK", 1.5), ("EXTEND", 7), ("EXTEND", "'a'")]
    ),
    "undefined": image(3, cards=["BSCALE  =", "BZERO   =", "BLANK   =", "EXTEND  =", "PCOUNT  =", "GCOUNT  ="]),
    "bad pcount": image(3, cards=[("PCOUNT", "'x'")]),
    "bad gcount": image(3, cards=[("GCOUNT", 1.5)]),
    "more gcount": image(3, cards=[("GCOUNT", 4), ("PCOUNT", 2), ("GCOUNT", 3)]),
    "blank cards": image(3, cards=["", "", "KEY     = 1", *[""] * 80]),
    "blank card at the end of a block": image(3, cards=[f"KEY{i:<5}= 1" for i in range(30)] + [""]),
    "long names": image(3, cards=["HIERARCH A B C = 1", "HIERARCH no value", "LONGER.THAN8 = 1", "hierarch a = 1"]),
    "bad name": image(3, cards=["LONGNAME\x01X = 1"]),
    "worse name": image(3, cards=[f"KEY{i:<5}= 1" for i in range(31)] + ["LONGNAME\xffX = 1"]),
    "zeros in cards": image(3, cards=["KEY     = 1 \0 2", "\0", "A\0B     = 1", "\0" * 80]),
    "bitpix": header(("SIMPLE", "T"), ("BITPIX", 12), ("NAXIS", 0)),
    "bitpix text": header(("SIMPLE", "T"), ("BITPIX", "'8'"), ("NAXIS", 0)),
    "order": header(("SIMPLE", "T"), ("NAXIS", 0), ("BITPIX", 8)),
    "no naxis": header(("SIMPLE", "T"), ("BITPIX", 8), ("KEY", 0)),
    "naxis text": header(("SIMPLE", "T"), ("BITPIX", 8), ("NAXIS", "'0'")),
    "naxis negative": header(("SIMPLE", "T"), ("BITPIX", 8), ("NAXIS", -1)),
    "naxis 1000": header(("SIMPLE", "T"), ("BITPIX", 8), ("NAXIS", 1000)),
    "naxis 100": image(*[1] * 100),
    "naxis 99": image(*[1] * 99),
    "naxis1 missing": header(("SIMPLE", "T"), ("BITPIX", 8), ("NAXIS", 2), ("NAXIS2", 4), ("NAXIS1", 4)),
    "naxis1 negative": header(("SIMPLE", "T"), ("BITPIX", 8), ("NAXIS", 1), ("NAXIS1", -4)),
    "naxis1 real": header(("SIMPLE", "T"), ("BITPIX", 8), ("NAXIS", 1), ("NAXIS1", 4.5)),
    "no end": image(3)[:240].ljust(2880),
    "lower case": header(("simple", "T"), ("BITPIX", 8), ("NAXIS", 0)),
    "extension first": image(3, primary=False),
    "table first": table(),
    "not FITS": b"\x89PNG\r\n" + bytes(range(256)) * 30,
    "text": b"hello\n" * 1000,
    "zeros": bytes(5760),
    "newline": b"\n" * 5760,
    "end first": header(),
    "blank first": header("", ("SIMPLE", "T")),
    "commentary first": header("COMMENT = 'x'"),
    "complex first": header("SIMPLE  = (1,"),
}
EXTENSIONS = {
    "simple": image(3),
    "iue": image(3, primary=False).replace(b"'IMAGE   '", b"'IUEIMAGE'"),
    "unknown": image(3, primary=False).replace(b"'IMAGE   '", b"'FOREIGN '"),
    "unknown and bad": header("XTENSION= 'FOREIGN '", ("BITPIX", 8), ("NAXIS", 1), ("NAXIS1", 5), ("PCOUNT", "'x'")),
    "blanks before": table().replace(b"'BINTABLE'", b"'  TABLE'  "),
    "no quotes": image(3, primary=False).replace(b"'IMAGE   '", b"IMAGE     "),
    "no closing quote": image(3, primary=False).replace(b"'IMAGE   '", b"'IMAGE    "),
    "undefined": image(3, primary=False).replace(b"'IMAGE   '", b"          "),
    "a3d": table().replace(b"'BINTABLE'", b"'A3DTABLE'"),
    "3d": table().replace(b"'BINTABLE'", b"'3DTABLE '"),
    "table": table(20, columns=("7A", "12X", "1QE", "J")),
    "table with keywords": table(
        cards=[
            ("TSCAL1", 2.5),
            ("TZERO1", "1D3"),
            ("TNULL1", -7),
            ("TDIM2", "'(3)'"),
            ("TSCAL2", "'x'"),
            ("TNULL2", "'x'"),
            ("TSCAL9", 2),
            ("TSCAL", 2),
            ("TSCALx", 2),
            ("TTYPE2", "'other'"),
            ("TTYPE2", 5),
            "TTYPE1  =",
            ("TZERO1", "(1,"),
            ("THEAP", 200),
            ("THEAP", "'x'"),
            "TNULL1  = 5 6",
        ]
    ),
    "strings": table(4, columns=("7A", "J"), cards=[("TDIM1", "'(3,2)'")]),
    "strings too wide": table(4, columns=("7A", "J"), cards=[("TDIM1", "'(9,2)'"), ("TDIM2", "'(9,2)'")]),
    "tdim first": table(4, columns=("7A", "J")).replace(b"TTYPE1  = 'column1'", b"TDIM1   = '(3,2)'  "),
    "bad form": table().replace(b"'3E'", b"'3?'"),
    "short form": table().replace(b"'3E'", b"'2E'"),
    "no form": table().replace(b"TFORM2", b"TFORMX"),
    "form number": table().replace(b"'3E'", b"12.0"),
    "theap": table(3, cards=[("THEAP", 500)]),
    "heap before the data": table(3, cards=[("THEAP", -10)]),
    "tfields 0": header(
        "XTENSION= 'BINTABLE'",
        ("BITPIX", 8),
        ("NAXIS", 2),
        ("NAXIS1", 0),
        ("NAXIS2", 0),
        ("PCOUNT", 0),
        ("GCOUNT", 1),
        ("TFIELDS", 0),
    ),
    "tfields 1000": table().replace(b"TFIELDS =                    3", b"TFIELDS =                 1000"),
    "tfields 2": table().replace(b"TFIELDS =                    3", b"TFIELDS =                    2"),
    "tfields 4": table().replace(b"TFIELDS =                    3", b"TFIELDS =                    4"),
    "gcount 2": table().replace(b"GCOUNT  =                    1", b"GCOUNT  =                    2"),
    "pcount bad": table().replace(b"PCOUNT  =                   40", b"PCOUNT  =                  -40"),
    "bitpix 16": table().replace(b"BITPIX  =                    8", b"BITPIX  =                   16"),
    "naxis 3": table().replace(b"NAXIS   =                    2", b"NAXIS   =                    3"),
    "naxis1 text": table().replace(b"NAXIS1  =                   24", b"NAXIS1  =                 '24'"),
    "no gcount": table().replace(b"GCOUNT  =", b"GCOUNX  ="),
    "gcount and name": table().replace(b"GCOUNT  =                    1", b"GCOUNX  =                    2"),
    "table without end": table()[:2880].replace(b"END     ", b"        "),
    "blank cards in a table": table(cards=["", "", ("KEY", 1), *[""] * 50]),
    "bad names in a table": table(cards=["LONGNAME\x01X = 1", "TLONGNAME\x01X = 1", "KEY     = (1,"]),
    "ascii": ascii_table(cards=[("TNULL1", "'*'"), ("TSCAL2", 2), ("TNULL2", "'" + "x" * 30 + "'"), ("THEAP", 5)]),
    "ascii with heap": ascii_table().replace(b"PCOUNT  =                    0", b"PCOUNT  =                    9"),
    "ascii without tbcol": ascii_table().replace(b"TBCOL2", b"TBCOLX"),
    "ascii tbcol 0": ascii_table().replace(b"TBCOL2  =                    7", b"TBCOL2  =                    0"),
    "ascii tbcol 13": ascii_table().replace(b"TBCOL2  =                    7", b"TBCOL2  =                   13"),
    "ascii tbcol text": ascii_table().replace(b"TBCOL2  =                    7", b"TBCOL2  =                  '7'"),
    "ascii too wide": ascii_table().replace(b"'F6.2'", b"'F7.2'"),
    "ascii bad form": ascii_table().replace(b"'F6.2'", b"'E'   "),
    "ascii without form": ascii_table().replace(b"TFORM2", b"TFORMX"),
    "huge": header("XTENSION= 'IMAGE   '", ("BITPIX", 8), ("NAXIS", 1), ("NAXIS1", 10**17)),
}


@pytest.mark.parametrize("mode", [READONLY, READWRITE])
@pytest.mark.parametrize("name", ODD)
def test_odd_files(tmp_path, name, mode):
    both = Both(tmp_path, ODD[name] + image(3, primary=False), mode)
    if both.handles[0]:
        visit(both)
    both.close()


@pytest.mark.parametrize("mode", [READONLY, READWRITE])
@pytest.mark.parametrize("name", EXTENSIONS)
def test_odd_extensions(tmp_path, name, mode):
    if mode == READWRITE and name in {"huge", "heap before the data"}:
        return  # CFITSIO fills the disk, and clears bytes of the HDU before
    with Both(tmp_path, image(3) + EXTENSIONS[name] + image(4, primary=False), mode) as both:
        visit(both)


def visit(both):
    both.ffthdu(Out(c_int), only_good=True)
    for number in [2, 1, 3, 4, 2]:
        both.ffmahd(number, Out(c_int), only_good=True)
        look(both)
    for name in "BSCALE KEY A LONGNAME NAXIS1 TTYPE1 LONGER.THAN8 HIERARCH".split():
        both.ffgkey(name, Text(71), Text(73), only_good=True)


def compressed(changes=(), columns=("COMPRESSED_DATA",), rows=5, more=()):
    """A table that holds a compressed image, whose data nobody reads here."""
    keys = {"ZIMAGE": "T", "ZBITPIX": 16, "ZNAXIS": 2, "ZNAXIS1": 30, "ZNAXIS2": 5, "ZTILE1": 30, "ZTILE2": 1}
    keys |= {"ZCMPTYPE": "'RICE_1'", "ZNAME1": "'BLOCKSIZE'", "ZVAL1": 32, "ZNAME2": "'BYTEPIX'", "ZVAL2": 2}
    keys |= dict(changes)
    lines = ["XTENSION= 'BINTABLE'", ("BITPIX", 8), ("NAXIS", 2), ("NAXIS1", 8 * len(columns)), ("NAXIS2", rows)]
    lines += [("PCOUNT", 0), ("GCOUNT", 1), ("TFIELDS", len(columns))]
    for i, name in enumerate(columns, 1):
        lines += [f"TTYPE{i}  = '{name}'", f"TFORM{i}  = '{'1D' if name.startswith('Z') else '1PB'}'"]
    lines += [(name, value) for name, value in keys.items() if value is not None]
    return header(*lines, *more) + padded(bytes(8 * len(columns) * rows))


COMPRESSED = {
    "plain": [],
    "one row": dict(changes={"ZTILE1": None, "ZTILE2": 5}, rows=1),
    "default tiles": dict(changes={"ZTILE1": None, "ZTILE2": None}),
    "all columns": dict(
        columns=["compressed_data", "UNCOMPRESSED_DATA", "GZIP_COMPRESSED_DATA", "ZSCALE", "ZZERO", "ZBLANK"]
    ),
    "constants": dict(changes={"ZSCALE": 2.5, "ZZERO": 3, "ZBLANK": -7, "BSCALE": 3, "BZERO": 32768, "ZBITPIX": -32}),
    "blank": dict(changes={"BLANK": -7, "ZBITPIX": -32, "ZQUANTIZ": "'NO_DITHER'"}),
    "bad constants": dict(changes={"ZSCALE": "'x'", "ZZERO": "", "ZBLANK": 3e10, "BSCALE": "'x'", "BZERO": "T"}),
    "twice": dict(columns=["COMPRESSED_DATA", "COMPRESSED_DATA"]),
    "zblank twice": dict(columns=["COMPRESSED_DATA", "ZBLANK", "ZBLANK"], changes={"ZBLANK": 4}),
    "no column": dict(columns=["COMPRESSED"]),
    "no type": dict(changes={"ZCMPTYPE": None}),
    "other type": dict(changes={"ZCMPTYPE": "'OTHER'"}),
    "old rice": dict(changes={"ZCMPTYPE": "'RICE_ONE'", "ZNAME2": "'NOISEBIT'", "ZVAL2": 0}),
    "rice the wrong way round": dict(changes={"ZVAL1": 4, "ZVAL2": 32}),
    "rice without size": dict(changes={"ZVAL1": None}),
    "rice with size 0": dict(changes={"ZVAL1": 0}),
    "rice with huge size": dict(changes={"ZVAL1": 3e10}),
    "gzip": dict(changes={"ZCMPTYPE": "'GZIP_2'", "ZVAL1": None}),
    "hcompress": dict(changes={"ZCMPTYPE": "'HCOMPRESS_1'", "ZVAL1": 2.5}),
    "hcompress without scale": dict(changes={"ZCMPTYPE": "'HCOMPRESS_1'", "ZVAL1": None}),
    "none": dict(changes={"ZCMPTYPE": "'NOCOMPRESS'"}),
    "no bitpix": dict(changes={"ZBITPIX": None}),
    "bad bitpix": dict(changes={"ZBITPIX": "'x'"}),
    "quantized": dict(changes={"ZBITPIX": -32, "ZQUANTIZ": "'SUBTRACTIVE_DITHER_1'", "ZDITHER0": 5, "ZSCALE": 1}),
    "quantized somehow": dict(changes={"ZBITPIX": -32, "ZQUANTIZ": "'SOMEHOW'"}),
    "quantized somehow with columns": dict(
        changes={"ZBITPIX": -32, "ZQUANTIZ": "'SOMEHOW'"}, columns=["COMPRESSED_DATA", "ZZERO"]
    ),
    "quantized integers": dict(changes={"ZQUANTIZ": "'SOMEHOW'"}),
    "no naxis": dict(changes={"ZNAXIS": None}),
    "naxis 0": dict(changes={"ZNAXIS": 0}),
    "naxis 7": dict(changes={"ZNAXIS": 7}),
    "naxis 3": dict(changes={"ZNAXIS": 3}),
    "tile 0": dict(changes={"ZTILE2": 0}),
    "tile negative": dict(changes={"ZTILE2": -1}),
    "tile text": dict(changes={"ZTILE2": "'x'"}),
    "size 0": dict(changes={"ZNAXIS2": 0}),
    "size negative": dict(changes={"ZNAXIS2": -5}),
    "size huge": dict(changes={"ZNAXIS2": 2**62, "ZNAXIS1": 2**62, "ZTILE1": 1}),
    "size smallest": dict(changes={"ZNAXIS2": -(2**63)}),
    "tile huge": dict(changes={"ZTILE2": 2**62}, rows=1),
    "rows": dict(rows=4),
    "not one": dict(changes={"ZIMAGE": "F"}),
    "duplicates": dict(more=[("ZBITPIX", 8), ("ZVAL1", 16), ("BSCALE", 2), ("BSCALE", 4), ("ZNAXIS", 1)]),
}


@pytest.mark.parametrize("name", COMPRESSED)
def test_compressed_images(tmp_path, name):
    content = image(3) + compressed(**dict(COMPRESSED[name])) + image(4, primary=False)
    # CFITSIO pushes messages about columns that nobody needs.
    has_all = name not in {"quantized", "quantized somehow", "constants", "blank"}
    with Both(tmp_path, content, READONLY, messages=has_all) as both:
        visit(both)
        both.ffmahd(2, Out(c_int), only_good=True)
        for name in ["BSCALE", "ZVAL1", "ZBITPIX", "ZNAXIS"]:
            both.ffgkey(name, Text(71), Text(73), only_good=True)


@pytest.mark.parametrize("path", REAL[::4] + ["many cards"], ids=lambda path: getattr(path, "name", path))
def test_a_header_as_one_text(tmp_path, path):
    """ffhdr2str, without comments, and without some keywords."""
    content = image(3, cards=CARDS + ["LAST    = 1"]) if path == "many cards" else path
    lists = [
        [],
        [b"NAXIS*", b"KEY2"],
        [b"*"],
        [b"TTYPE#", b"SIMPLE", b"XTENSION", b"COMMENT", b""],
        [b"key1", b"HIERARCH*"],
    ]
    with Both(tmp_path, content, READONLY) as both:
        for number in range(1, 4):
            both.ffmahd(number, None, only_good=True)
            for names in lists:
                for without_comments in [0, 1]:
                    answers = [header_text(both, i, without_comments, names) for i in range(2)]
                    both.compare("ffhdr2str", (without_comments, names), answers)


def header_text(both, i, without_comments, names):
    functions, text, count, status = libraries()[i].functions, c_void_p(), c_int(), c_int(0)
    array = (c_char_p * max(len(names), 1))(*names)
    handle = both.handles[i]
    functions.ffhdr2str(handle, without_comments, array, len(names), byref(text), byref(count), byref(status))
    found = cast(text, c_char_p).value
    functions.fffree(text, byref(status))
    return status.value, count.value, found, both.messages(i)


def test_where_the_bytes_of_a_file_are(tmp_path):
    """fits_get_diskfile_fd and fits_get_memory, which CFITSIO does not have."""
    content, ours = image(300, 20), libraries()[1].functions
    (tmp_path / "image.fits").write_bytes(content)
    (tmp_path / "image.fits.gz").write_bytes(gzip.compress(content))
    for name, is_on_disk in ("image.fits", True), ("image.fits.gz", False):
        handle, size, status = c_void_p(), c_longlong(-1), c_int(0)
        assert ours.ffopentest(10, byref(handle), str(tmp_path / name).encode(), READONLY, byref(status)) == 0
        memory = ours.fits_get_memory(handle, byref(size))
        assert (ours.fits_get_diskfile_fd(handle) >= 0, memory is None) == (is_on_disk, is_on_disk)
        assert (string_at(memory, size.value) if memory else size.value) == (0 if is_on_disk else content)
        assert ours.ffclos(handle, byref(status)) == 0
    assert (ours.fits_get_memory(None, byref(size)), size.value) == (None, 0)


def damage(content, chance, numbers=(0, 1, 7, 100, -1, 2**31, 2**40, 2**63)):
    """Change some values in headers, or cards as a whole."""
    content = bytearray(content)
    cards = [i for i in range(0, len(content), 80) if content[i : i + 80].isascii() and content[i + 8 : i + 9] == b"="]
    for _ in range(chance.choice([1, 1, 2, 5])):
        at = chance.choice(cards)
        match chance.randrange(6):
            case 0:
                content[at + chance.randrange(80)] = chance.randrange(32, 127)
            case 1:
                # An HDU with a negative size makes CFITSIO go round in circles.
                number = chance.choice(numbers[:4] if b"COUNT" in content[at : at + 8] else numbers)
                content[at + 10 : at + 30] = f"{number:>20}".encode()
            case 2:
                other = chance.choice(cards)
                content[at : at + 80] = content[other : other + 80]
            case 3:
                content[at : at + 80] = b" " * 80
            case 4:
                values = [b"'text'", b"T", b"1.5", b"'", b"(1, 2)", b""]
                # When NAXIS2 has no value, CFITSIO cannot write a table, and cannot leave it.
                values = values[: 5 if content[at : at + 6] == b"NAXIS2" else 6]
                content[at + 10 : at + 30] = chance.choice(values).ljust(20)
            case 5:
                content[at + 29] = chance.choice(b"0123456789")
    return bytes(content)


@pytest.mark.parametrize("mode", [READONLY, READWRITE])
@pytest.mark.parametrize("seed", range(150))
def test_damaged_headers(tmp_path, seed, mode):
    chance = random.Random(seed)
    # An unknown extension just before a compressed image would show what CFITSIO forgets to reset.
    content = chance.choice([FILE, image(3) + compressed()])
    # In a file that it can write, CFITSIO fills up what is missing, and huge sizes would fill the disk.
    content = damage(content, chance, *[(0, 1, 7, 100)] * (mode == READWRITE))
    both = Both(tmp_path, content, mode)
    if both.handles[0]:
        visit(both)
    both.close()


@pytest.mark.parametrize("call", [("ffiblk", 1, 0), ("ffiblk", 2, 1), ("ffprec", b"NEW     = 1")])
def test_nothing_grows_in_a_file_that_is_only_read(tmp_path, call):
    """That is an error at once. CFITSIO finds out when it writes its buffers, or never."""
    path, ours = tmp_path / "file.fits", libraries()[1].functions
    path.write_bytes(FILE)
    handle, status = c_void_p(), c_int()
    ours.ffdkopn(byref(handle), bytes(path), READONLY, byref(status))
    assert getattr(ours, call[0])(handle, *call[1:], byref(status)) == 112
    status.value = 0
    assert ours.ffclos(handle, byref(status)) == 0
    assert libraries()[1].messages() == [b"Error: trying to write to READONLY file."]
    assert path.read_bytes() == FILE
