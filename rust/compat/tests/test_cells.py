"""Values for columns: every type of column with every type in memory, over many rows, in parts of cells, in heaps."""

import ctypes
import random
from ctypes import byref, c_int, c_longlong, c_void_p

import numpy as np
import pytest
from both import READWRITE, Both, Out, libraries
from test_files import card, header, image, padded
from test_plain_images import CODES, noise

from test_tables import ASCII, BINARY, create

TBIT, TLOGICAL, TSTRING, TCOMPLEX, TDBLCOMPLEX = 1, 14, 16, 83, 163
BITPIX = {"B": 8, "S": 10, "I": 16, "U": 20, "J": 32, "V": 40, "K": 64, "W": 80}
"""Of an image whose pixels have the type of a column, if there can be one."""

FORMS = "B S I U J V K W E D C M X 12X A 7A 12A3 5B 2S 3I 2U 4J 2V 3K 2W 3E 2D 2C 2M 900E 3000B".split()
HEAPS = "PB PS PI PU PJ PV PK PW PE PD PC PM PA QB QI QJ QE QD QM".split()
FIELDS = "I2 I5 I12 F5.2 F12.7 E10.3 E20.12 D25.17".split()


def make(both, form, kind=BINARY):
    """A table with this column between two others. All of its rows are written, or CFITSIO finds no place for more."""
    create(both, ["I5", form, "I3"] if kind == ASCII else ["J", form, "3B"], 5, kind)
    both.ffgnrw(Out(ctypes.c_long))
    width = both.members()["rowlength"]
    both.ffptbb(1, 1, 5 * width, (b" " if kind == ASCII else b"\0") * 5 * width)


def values(kind, count, chance, form):
    """An array of numbers, and its code. Complex ones are pairs."""
    stored = BITPIX.get(form.strip("0123456789PQ"), -32)
    if kind in "FD":
        pairs = noise({"F": "f4", "D": "f8"}[kind], 2 * count, chance, stored)
        return {"F": TCOMPLEX, "D": TDBLCOMPLEX}[kind], pairs
    return CODES[kind], noise(kind, count, chance, stored)


KINDS = [*CODES, "F", "D"]


@pytest.mark.parametrize("form", [*FORMS, *HEAPS, *FIELDS])
def test_numbers(tmp_path, form):
    """Random parts of a column, between two others, are written with all types."""
    chance, dice = np.random.default_rng(7), random.Random(form)
    kind = ASCII if form in FIELDS else BINARY
    with Both(tmp_path, messages=False) as both:
        both.create()
        make(both, form, kind)
        if form.strip("0123456789PQ") in "BIJKSUVW":
            both.ffprec(card("TNULL2", 7).rstrip())
        elif kind == ASCII and form[0] != "A":
            both.ffprec("TNULL2  = '*'")
        create(both, ["J"], 3)
        both.ffmahd(2, None)
        [_, repeat, _] = both.ffgtclll(2, Out(c_int), Out(c_longlong), Out(c_longlong))
        scale = None
        for step in range(160):
            if step % 40 == 0:
                scale = None
                both.ffmahd(3 if step % 80 else 2, None)  # the last one, and one with another behind it
                if step % 80:
                    both.ffmahd(2, None)
            if step % 31 == 30:
                scale = dice.choice([(1.0, 0.0), (2.0, 0.0), (1.0, 32768.0), (0.01, -3.0), (1.0, 2.0**31)])
            if scale:
                both.fftscl(2, *scale)  # every time, because CFITSIO forgets it when it inserts more than one block
            row, first = dice.randint(1, 12), dice.randint(1, max(1, min(repeat, 9)))
            count = dice.choice([0, 1, 1, 2, 3, 10, 40])
            its_kind = "u1" if "A" in form else dice.choice(KINDS)
            code, numbers = values(its_kind, count, chance, form)
            if form.endswith(("K", "W")) and its_kind[0] in "fFD":
                numbers = np.clip(numbers, -1e15, 1e15)
            numbers = np.nan_to_num(numbers, posinf=1.0, neginf=2.0) if kind == ASCII else numbers
            both.ffpcl(code, 2, row, first, count, numbers.ctypes.data)
            if scale:
                both.fftscl(2, *scale)
            both.members()


@pytest.mark.parametrize("form", ["L", "3L", "PL", "J", "A"])
def test_logicals(tmp_path, form):
    dice = random.Random(form)
    with Both(tmp_path, messages=False) as both:
        both.create()
        make(both, form)
        for step in range(60):
            if step == 30:
                create(both, ["J"], 3)
                both.ffmahd(2, None)
            row, first, count = dice.randint(1, 9), dice.randint(1, 4), dice.choice([1, 2, 5])
            if form in "J A":
                row = first = 1  # We refuse other types before the table gets longer, and CFITSIO after that.
            bits = bytes(dice.choice([0, 1, 2, 7]) for _ in range(count))
            if step % 3:
                both.ffpcl(TLOGICAL, 2, row, first, count, bits)
            else:
                both.ffpcn(TLOGICAL, 2, row, first, count, bits, b"\7")
            if form == "L" and step % 5 == 0:
                both.ffptbb(row, 5, 1, bytes([dice.randrange(256)]))
            both.members()


@pytest.mark.parametrize("form", ["X", "7X", "8X", "12X", "40X", "2B", "PX", "PB"])
def test_bits(tmp_path, form):
    dice = random.Random(form)
    with Both(tmp_path, messages=False) as both:
        both.create()
        make(both, form)
        [_, most, _] = both.ffgtclll(2, Out(c_int), Out(c_longlong), Out(c_longlong))
        most = 40 if form[0] == "P" else -(-most // 8) * 8 if form.endswith("X") else most * 8
        for step in range(100):
            if step == 50:
                create(both, ["J"], 3)
                both.ffmahd(2, None)
            row, first, count = dice.randint(1, 9), dice.randint(1, most + 1), dice.choice([1, 2, 5, 8, 21, 100])
            both.ffpcl(TBIT, 2, row, first, count, bytes(dice.choice([0, 1, 9]) for _ in range(count)))
            both.members()


TEXTS = ["", " ", "a", "a ", " a", "abcdefg", "abcdefghijklmnopqrstuvwxyz", "a b  ", "   ", "\xe9", "x\ty"]


@pytest.mark.parametrize("form", ["A", "7A", "0A", "12A3", "3000A", "PA", "QA(9)", "A7", "J"])
def test_texts(tmp_path, form):
    dice, kind = random.Random(form), ASCII if form == "A7" else BINARY
    with Both(tmp_path, messages=False) as both:
        both.create()
        make(both, form, kind)
        for step in range(60):
            if step == 30:
                create(both, ["J"], 3)
                both.ffmahd(2, None)
            row, first, count = dice.randint(1, 9), dice.choice([1, 1, 2, 5]), dice.choice([1, 2, 5])
            if form[0] in "PQ":
                first = count = 1
            texts = [dice.choice(TEXTS).encode("latin-1") for _ in range(count)]
            both.ffpcl(TSTRING, 2, row, first, count, (ctypes.c_char_p * count)(*texts))
            both.members()


@pytest.mark.parametrize("form", ["B", "I", "3J", "K", "E", "2D", "C", "2M", "L", "7A", "PJ", "PE", "PC", "A7", "I5"])
def test_missing(tmp_path, form):
    """Values that are missing, some between others and some alone. In an ASCII table, elements after the first one are
    in the rows below."""
    chance, dice = np.random.default_rng(3), random.Random(form)
    kind = ASCII if form in {"A7", "I5"} else BINARY
    with Both(tmp_path) as both:
        both.create()
        make(both, form, kind)
        both.ffpclu(2, 1, 1, 1)
        both.ffprec("TNULL2  = 'none'" if kind == ASCII else card("TNULL2", 7).rstrip())
        both.ffflus()
        both.ffmahd(2, None)
        for step in range(60):
            if step == 30:
                create(both, ["J"], 3)
                both.ffmahd(2, None)
            row, first, count = dice.randint(1, 9), dice.choice([1, 1, 2, 5]), dice.choice([1, 2, 4, 30])
            if form == "PC":
                first = 1
            if "A" not in form and form != "L":
                types = ["f4", "f8"] if form[-1] in "CM" else ["u1", "i2", "i4", "i8", "f4", "f8"]
                numbers = chance.integers(0, 4, count).astype(dice.choice(types))
                code = CODES[numbers.dtype.str[1:]]
                both.ffpcn(code, 2, row, first, count, numbers.ctypes.data, np.ones(1, numbers.dtype).ctypes.data)
                both.members()
            elif form in {"7A", "A7"}:
                texts = [dice.choice([b"gone", b"a", b"some text"]) for _ in range(count)]
                both.ffpcn(TSTRING, 2, row, first, count, (ctypes.c_char_p * count)(*texts), b"gone")
                both.members()
            if form[0] == "P":
                [count, _] = both.ffgdessll(2, row, 1, Out(c_longlong), Out(c_longlong))
                first, count = 1, count // 2
            both.ffpclu(2, row, first, count)
            both.members()


def test_overflow(tmp_path):
    """Numbers that do not fit are an error with a message, but all others are there."""
    numbers = np.array([1, 300, -5, 7], "i4")
    with Both(tmp_path) as both:
        both.create()
        create(both, ["B", "4B", "PB", "E"], 1)
        for column in 1, 2, 3, 4:
            both.ffpcl(31, column, 1, 1, 4, numbers.ctypes.data)
        both.members()


@pytest.mark.parametrize("form, kind, zero", [("S", "i1", 0), ("2U", "u2", 0), ("U", "u2", 32768), ("3V", "u4", 0)])
def test_other_codes(tmp_path, form, kind, zero):
    """CFITSIO knows the codes S, U and V in the header of a file, but cannot write such numbers."""
    limits = np.iinfo(kind)
    numbers = np.array([limits.max, limits.min, 7, limits.max // 3, 1, 2], kind)
    path, width, repeat = tmp_path / "file.fits", numbers.itemsize, int(form[:-1] or 1)
    cards = {"XTENSION": "'BINTABLE'", "BITPIX": 8, "NAXIS": 2, "NAXIS1": width * repeat, "NAXIS2": 6 // repeat}
    cards |= {"PCOUNT": 0, "GCOUNT": 1, "TFIELDS": 1, "TFORM1": f"'{form}'", "TZERO1": zero}
    path.write_bytes(image(3) + header(*cards.items()) + bytes(2880))
    call, handle, status = libraries()[1].functions, c_void_p(), c_int(0)
    call.ffdkopn(byref(handle), bytes(path), READWRITE, byref(status))
    call.ffmahd(handle, 2, None, byref(status))
    call.ffpcl(handle, CODES[kind], 1, 1, 1, 6, numbers.ctypes.data_as(c_void_p), byref(status))
    call.ffclos(handle, byref(status))
    assert status.value == 0
    assert path.read_bytes()[-2880:] == padded((numbers.astype(">i8") - zero).astype(f">i{width}").tobytes())


def test_missing_behind_the_end_of_an_array(tmp_path):
    """CFITSIO goes on somewhere behind the array, and we stop where it ends."""
    both = Both(tmp_path)
    both.create()
    make(both, "PE")
    ones = np.ones(4, "f4")
    for row in 1, 2:
        both.ffpcl(CODES["f4"], 2, row, 1, 4, ones.ctypes.data)
    both.ffpclu(2, 1, 3, 4)
    both.ffpclu(2, 1, 5, 1)
    assert both.status == 308
    both.ffclos()
    files = [path.read_bytes() for path in both.paths]
    [theirs, ours] = [(file.count(b"\xff" * 4), file.count(b"\x3f\x80\0\0")) for file in files]
    assert theirs[1] < 6
    assert ours == (2, 6)
