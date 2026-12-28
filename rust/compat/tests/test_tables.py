"""Tables: creating them, their columns, and the values in them."""

import ctypes
import random
import re
import struct
from ctypes import c_double, c_int, c_long, c_longlong

import pytest
from both import Both, Differs, Out, Text
from test_files import ascii_table, image, table

ASCII, BINARY = 1, 2


def texts(items):
    """An array of C strings."""
    return (ctypes.c_char_p * max(len(items), 1))(*[item.encode() for item in items])


def create(both, forms, rows=0, kind=BINARY, names=None, units=None, name="", **options):
    names = names or [f"column{i}" for i in range(1, len(forms) + 1)]
    units = texts(units) if units else None
    return both.ffcrtb(kind, rows, len(forms), texts(names), texts(forms), units, name, **options)


def look(both):
    """Compare what the current table says about itself."""
    both.members()
    both.ffgnrw(Out(c_long))
    [count] = both.ffgncl(Out(c_int))
    for number in range(count + 2):
        kind = (Out(c_int), Out(c_long), Out(c_long))
        both.ffgtcl(number, *kind)
        both.ffgtclll(number, *kind)
        both.ffeqty(number, *kind, only_good=True)
        numbers = Out(c_double), Out(c_double)
        both.ffgacl(number, Text(), Out(c_long), Text(), Text(), *numbers, Text(), Text())


KINDS = {
    BINARY: "L X 12X B S I U J V K W E D C M A 7A 12A3 0A 0J 5L 3B 4S 2I 3U 7J 2V 3K 2W 1000E 4D 2C 3M PL(3) 1PX(9) "
    "PB(0) PS PI(3) PU PJ PV PK PW PE PD PC PM PA(12) QE(5) 1QB QA QW a8 8a9 3a7 1pe(3) 1qd".split(),
    ASCII: "A1 A20 I2 I5 I12 F5.2 F12.7 E10.3 E20.12 D25.17 a3 f7.1".split(),
}


@pytest.mark.parametrize("kind", [BINARY, ASCII])
def test_create(tmp_path, kind):
    """Tables with every type of column, one by one and all at once, in a file with nothing in it and in others."""
    for number, forms in enumerate([[], KINDS[kind], KINDS[kind][::-1], *[[form] for form in KINDS[kind]]]):
        with Both(tmp_path / str(number)) as both:
            both.create()
            units = [["", "m", "km / s"][i % 3] for i in range(len(forms))]
            create(both, forms, number % 4, kind, units=units, name=["", "first"][number % 2])
            both.members()
            look(both)
            names = [
                ["", "same", f"NAME {i}", "a name of more than 20 characters" * 3][i % 4] for i in range(len(forms))
            ]
            create(both, forms, 3, kind, names=names, name="second")
            look(both)
            both.ffmahd(2, None)
            look(both)
            create(both, ["J", "PE"], 2)


@pytest.mark.parametrize(
    ("forms", "rows", "kind"),
    [
        (["J"], -1, BINARY),
        (["J"], 1, 0),
        (["J"], 1, 7),
        (["J", "H"], 1, BINARY),
        (["J", ""], 1, BINARY),
        (["I5", "J"], 1, ASCII),
        (["I5", "I0"], 1, ASCII),
        (["J"] * 1000, 1, BINARY),
    ],
)
def test_create_what_cannot_be(tmp_path, forms, rows, kind):
    with Both(tmp_path) as both:
        both.create()
        create(both, forms, rows, kind)
        assert both.status > 0


def test_names(tmp_path):
    names = "Flux flux FLUX_ERR a b? 12 *x x1 x12 2 e_1 é".split() + ["with blank", ""]
    with Both(tmp_path) as both:
        both.create()
        create(both, ["J"] * len(names), names=names)
        wanted = [
            *names,
            "FLUX*",
            "flux",
            "Flux ",
            "x#",
            "X?",
            "*",
            "?",
            "#",
            "0",
            "3",
            "15",
            "14 ",
            " 3",
            "none",
            "-1",
        ]
        for name in [*wanted, "a" * 80, "with*", "*blank", "1.0"]:
            for sees_case in 0, 1:
                both.ffgcno(sees_case, name.encode("latin-1"), Out(c_int))


def test_scales(tmp_path):
    """What type numbers have when they are scaled. When the scale is negative, CFITSIO mixes up the smallest and the
    largest number, and we do not."""
    scales = [1.0, 2.0, 0.5, 0.0, 256.0, 1e30]
    zeros = [0.0, -128.0, 32768.0, 2.0**31, 2.0**63, -(2.0**31), 0.5, 65535.0, 3e9]
    with Both(tmp_path) as both:
        both.create()
        create(both, ["B", "I", "J", "K", "E", "A", "PI", "PJ"])
        for column in range(1, 9):
            for scale in scales:
                for zero in zeros:
                    both.fftscl(column, scale, zero)
                    both.ffeqty(column, Out(c_int), Out(c_long), Out(c_long), only_good=True)
        both.ffmahd(1, None)
        both.fftscl(1, 2.0, 0.0)
        both.ffgnrw(Out(c_long))
        both.ffgncl(Out(c_int))


@pytest.mark.parametrize("form", ["5A", "2000A", "4000A", "100000A"])
def test_bytes(tmp_path, form):
    """Bytes of rows: behind the end of the table, over many rows, and in a table with others behind it."""
    width = int(form[:-1]) + 4
    data = bytes(i % 251 for i in range(width * 7))
    with Both(tmp_path) as both:
        both.create()
        create(both, [form, "J"])
        both.ffptbb(1, 1, width * 3, data)
        both.members()
        both.ffptbb(6, 3, width, data[5:])
        both.members()
        create(both, ["J"], 5)
        both.ffmahd(2, None)
        both.ffptbb(2, 5, width * 6 + 1, data)
        both.members()
        both.ffptbb(20, 1, 0, None)
        for row, first, count in [(1, 1, width * 8), (3, 2, 1), (8, width, 1), (8, width, 2), (9, 1, 1), (0, 1, 1)]:
            both.ffgtbb(row, first, count, Out(ctypes.c_ubyte, count), only_good=True)
        both.ffgtbb(1, 0, 1, Out(ctypes.c_ubyte), only_good=True)
        both.ffptbb(1, 0, 1, b"1")
        both.ffptbb(0, 1, 1, b"1")


def test_descriptors(tmp_path):
    with Both(tmp_path) as both:
        both.create()
        create(both, ["PE", "J", "QB"], 4)
        both.ffptbb(1, 1, 28 * 4, bytes(range(28 * 4)))
        both.ffflus()
        both.ffmahd(2, None)
        for column in 1, 3:
            for row in 1, 4:
                both.ffgdessll(column, row, 1, Out(c_longlong), Out(c_longlong))
                both.ffgdessll(column, row, 1, None, Out(c_longlong))
            both.ffgdessll(column, 1, 4, Out(c_longlong, 4), Out(c_longlong, 4))
            both.ffgdessll(column, 2, 2, Out(c_longlong, 2), None)
        both.ffgdessll(2, 1, 1, Out(c_longlong), Out(c_longlong))


def filled(both, forms, rows, kind=BINARY, **options):
    """A table with a pattern in its rows."""
    create(both, forms, rows, kind, **options)
    both.ffgnrw(Out(c_long))
    size = both.members()["rowlength"] * rows
    pattern = b"12 4 678" if kind == ASCII else bytes(range(1, 252))
    is_variable = any(form.strip("01")[0] in "PQ" for form in forms)
    both.ffptbb(1, 1, size, bytes(size) if is_variable else (pattern * (size // len(pattern) + 1))[:size])


FORMS = {
    BINARY: "J 3E 7A X L 12X PE QB PA PC 5000A 2I PX U S W V 1PJ(7) 0J D".split(),
    ASCII: "I5 A7 F8.3 E12.5 A1 I3 A3000".split(),
}
CARDS = ["TNULL{}  = 7", "TUNIT{}  = 'm'", "TDIM{}   = '(1,1)'", "TDISP{}  = 'I5'", "TLMIN{}  = 1", "TCUNI{}  = 'x'"]
CARDS += ["TSCAL{}  = 2.0", "T_WISE{} = 1", "TTYP{}   = 'x'"]


@pytest.mark.parametrize("seed", range(100))
def test_changes(tmp_path, seed):
    """Rows, columns and values come and go in a table with others behind it, or behind which there is nothing."""
    dice = random.Random(seed)
    kind = ASCII if seed % 4 == 3 else BINARY
    forms = [dice.choice(FORMS[kind]) for _ in range(dice.randint(1, 9))]
    with Both(tmp_path) as both:
        both.create()
        filled(both, forms, dice.choice([1, 5, 400]), kind)
        for _ in range(dice.randint(0, 5)):
            both.ffprec(dice.choice(CARDS).format(dice.randint(1, 7)))
        if seed % 2:
            filled(both, ["J", "PE"], 3)
            filled(both, ["I5"], 30, ASCII)
        both.ffmahd(2, None)
        for _ in range(50):
            [rows] = both.ffgnrw(Out(c_long))
            [columns] = both.ffgncl(Out(c_int))
            row, column = dice.randint(1, max(rows, 1)), dice.randint(1, max(columns, 1))
            action = dice.randrange(12)
            if action <= 1:
                both.ffirow(dice.randint(0, rows), dice.choice([1, 2, 7, 300]))
            elif action <= 3 and rows:
                both.ffdrow(row, dice.randint(1, max(1, min(rows - row + 1, dice.choice([1, 3, 1000])))))
            elif action == 5 and columns > 1:
                both.ffdcol(column)
            elif action == 6:
                both.ffprec(dice.choice(CARDS).format(column))
            elif action == 7:
                both.ffflus()
            elif action == 8:
                both.ffthdu(Out(c_int))
            elif columns:
                action = 9
                [code, _, _] = both.ffgtcl(column, Out(c_int), Out(c_long), Out(c_long))
                write_any(both, code, column, row, dice)
            if both.status and action <= 5:
                return  # because CFITSIO has changed half of what it wanted to
            if action <= 1 or action > 8:
                # CFITSIO visits all HDUs when it inserts more than one block, and reads this header again.
                both.ffthdu(Out(c_int))
            both.members()
        for number in range(both.ffthdu(Out(c_int))[0]):
            both.ffmahd(number + 1, None)
            both.members()


@pytest.mark.parametrize(("rows", "are_there"), [(100, [True, True]), (300, [False, True])])
def test_what_comes_behind_the_last_hdu_stays(tmp_path, rows, are_there):
    """Nobody knows what it is. CFITSIO moves it for one more block, and writes over it for several."""
    both = Both(tmp_path, image(3) + table(5) + b" " * 2880)
    both.ffmahd(2, None)
    both.ffirow(5, rows)
    both.ffclos()
    assert [path.read_bytes().endswith(b" " * 2880) for path in both.paths] == are_there


def test_more_rows_before_an_empty_heap(tmp_path):
    """CFITSIO leaves THEAP as it was. Then the heap starts within the new rows, and its first array overwrites them."""
    both = Both(tmp_path)
    both.create()
    create(both, ["J", "PJ"], 2)
    both.ffprec("THEAP   =                   24")
    both.ffrdef()
    both.ffpcl(41, 1, 5, 1, 1, (c_long * 1)(7))
    both.ffclos()
    assert b"THEAP   =                   24" in both.paths[0].read_bytes()
    assert b"THEAP   =                   60" in both.paths[1].read_bytes()


def write_any(both, code, column, row, dice):
    """Write a few values of a type that fits."""
    count = dice.choice([1, 2, 5, 40]) if code < 0 else 1
    if abs(code) == 16:
        text = dice.choice(["", "a", "some text"]) * dice.choice([1, 1, 500])
        both.ffpcl(16, column, row, 1, 1, texts([text]))
    elif abs(code) in (1, 14):
        both.ffpcl(abs(code), column, row, 1, count, bytes(dice.choice([0, 1]) for _ in range(count)))
    else:
        code = 83 if abs(code) in (83, 163) else 21
        numbers = (ctypes.c_short * (4 * count))(*[dice.randrange(100) for _ in range(4 * count)])
        both.ffpcl(code, column, row, 1, count, numbers, only_good=True)


def test_changes_that_cannot_be(tmp_path):
    with Both(tmp_path, image(3) + ascii_table()) as both:
        for number in 1, 2:
            both.ffmahd(number, None)
            for after, count in [(0, 0), (-1, 1), (5, 1), (1, -1), (4, 0)]:
                both.ffirow(after, count)
            for first, count in [(0, 1), (5, 1), (1, 5), (4, 2), (1, -1), (1, 0)]:
                both.ffdrow(first, count)
            for column in 0, 3:
                both.ffdcol(column)
            both.members()


@pytest.mark.parametrize("count", [1, 1000])
def test_rows_after_new_ones(tmp_path, count):
    """Rows written behind the end, then others put before them, and then more behind the end: CFITSIO does not count
    the last ones in NAXIS2, and nobody finds them again."""
    both = Both(tmp_path)
    both.create()
    create(both, ["J"], 4)
    both.ffpcl(41, 1, 6, 1, 1, (c_long * 1)(7))
    both.ffirow(0, count)
    both.ffpcl(41, 1, 6 + count + 1, 1, 1, (c_long * 1)(7))
    with pytest.raises(Differs, match="NAXIS2"):
        both.close()
    theirs, ours = (int(re.search(rb"NAXIS2  = +(\d+)", path.read_bytes())[1]) for path in both.paths)
    assert (theirs, ours) == (6 + count, 7 + count)


def test_a_scale_stays_when_rows_need_more_blocks(tmp_path):
    """CFITSIO reads the header again when it needs more than one new block, and then stores numbers without the
    scale."""
    both = Both(tmp_path)
    both.create()
    create(both, ["J"], 4)
    both.ffcrim(8, 0, None)
    both.ffmahd(2, None)
    both.fftscl(1, 2.0, 0.0)
    both.ffirow(4, 2000)
    both.ffpcl(41, 1, 1, 1, 1, (c_long * 1)(10))
    both.ffclos()
    theirs, ours = (path.read_bytes()[2 * 2880 :][:4] for path in both.paths)
    assert (theirs, ours) == (b"\0\0\0\x0a", b"\0\0\0\x05")


@pytest.mark.parametrize("change", [("ffdrow", 182, 1), ("ffirow", 110, 50), ("ffdcol", 1)])
def test_rows_that_nobody_has_written(tmp_path, change):
    """A new table has its rows in the header alone. CFITSIO does not find them in the file when they have to move. Here
    they are 0, as if somebody had written that."""
    both, contents = Both(tmp_path), []
    for is_written in (False, True):
        both.create("!{}")
        create(both, ["100E", "J"], 200)
        if is_written:
            both.ffptbb(1, 1, 404 * 200, bytes(404 * 200))
            getattr(both, change[0])(*change[1:])
            both.close()
        else:
            with pytest.raises(Differs, match=r"CFITSIO:  \((107|108), .*\n  torchfits: \(0, "):
                getattr(both, change[0])(*change[1:])
            with pytest.raises(Differs):
                both.close()
        contents.append(both.paths[1].read_bytes())
    assert contents[0] == contents[1]


def test_descriptors_of_rows_that_are_not_there(tmp_path):
    """CFITSIO gives what is there instead of a row, if the file goes on for so long."""
    both = Both(tmp_path, image(3) + table(5) + image(3, primary=False))
    both.ffmahd(2, None)
    both.ffgdessll(3, 1, 5, Out(c_longlong, 5), Out(c_longlong, 5))
    for row, count, theirs in [(6, 1, 0), (5, 2, 0), (0, 1, 0), (10**6, 1, 107)]:
        with pytest.raises(Differs, match=rf"CFITSIO:  \({theirs}, .*\n  torchfits: \(307, 307, "):
            both.ffgdessll(3, row, count, Out(c_longlong, 2), Out(c_longlong, 2))
    both.close()


def test_many_new_blocks_before_other_hdus(tmp_path):
    """On its way through all HDUs behind, CFITSIO counts them, and closes the table, so that TFORM is right again.
    Here both happen when the table is left."""
    both = Both(tmp_path)
    both.create()
    create(both, ["PJ"], 300)
    both.ffcrim(8, 0, None)
    both.close()
    both.open()
    both.ffmahd(2, None)
    both.ffpcl(41, 1, 1, 1, 9, (c_long * 9)(*range(9)))
    both.ffirow(300, 1000)
    with pytest.raises(Differs, match=r"'maxhdu': 2, .*'PJ\(9\)'.*\n.*'maxhdu': 1, .*'PJ'"):
        both.members()
    both.ffmahd(3, None)
    both.ffmahd(2, None)
    both.members()
    both.close()


def test_missing_numbers_in_a_column_of_complex_ones(tmp_path):
    """CFITSIO counts in complex numbers where the missing ones are, and in plain ones where the others are."""
    both = Both(tmp_path)
    both.create()
    create(both, ["2M"], 2)
    numbers = (c_long * 4)(5, 6, 7, 8)
    both.ffpcn(41, 1, 1, 1, 4, numbers, (c_long * 1)(6))
    both.ffpcn(41, 1, 2, 1, 4, numbers, (c_long * 1)(8))
    both.ffclos()
    theirs, ours = (path.read_bytes() for path in both.paths)
    assert [b"NAXIS2  =                    3" in content for content in (theirs, ours)] == [True, False]
    nan = b"\xff" * 8
    first, second, third, last = (struct.pack(">d", number) for number in numbers)
    assert ours[2 * 2880 :][:64] == first + nan + third + last + first + second + third + nan


def test_missing_texts(tmp_path):
    """Of several texts in one row, only the first becomes a missing one in CFITSIO."""
    both = Both(tmp_path)
    both.create()
    create(both, ["12A4"], 2)
    both.ffptbb(1, 1, 24, b"some" * 6)
    both.ffpclu(1, 1, 2, 4)
    both.ffclos()
    theirs, ours = (path.read_bytes()[2 * 2880 :][:24] for path in both.paths)
    assert theirs == b"some\0   some" + b"\0   somesome"
    assert ours == b"some\0   \0   " + b"\0   \0   some"
