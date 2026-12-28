"""Damaged tables: headers that do not fit to the file, and descriptors that point anywhere."""

import ctypes
import io
import random
import resource
from ctypes import byref, c_double, c_int, c_long, c_longlong, c_void_p

import pytest
from astropy.io import fits
from both import READONLY, READWRITE, Both, Out, libraries
from test_files import ascii_table, card, damage, header, image, padded, table


def binary(rows=5, data=None, heap=100, **changes):
    """A table with a number, two descriptors and a text. `changes` replace values in its header, or add cards."""
    values = {"XTENSION": "'BINTABLE'", "BITPIX": 8, "NAXIS": 2, "NAXIS1": 33, "NAXIS2": rows, "PCOUNT": heap}
    values |= {"GCOUNT": 1, "TFIELDS": 4, "TFORM1": "'J'", "TFORM2": "'PJ'", "TFORM3": "'QE'", "TFORM4": "'5A'"}
    data = data or b"".join(row(i, (3, 12 * i % 90), (2, 8 * i % 90)) for i in range(rows))
    return image(3) + header(*(values | changes).items()) + padded(data + bytes(i % 251 for i in range(heap)))


def row(number, short=(1, 0), long=(1, 0)):
    descriptors = [value.to_bytes(4, signed=value < 0) for value in short]
    descriptors += [value.to_bytes(8, signed=value < 0) for value in long]
    return b"".join([number.to_bytes(4), *descriptors, b"text ."])[:33]


def short(*descriptors):
    return binary(len(descriptors), b"".join(row(i, short=pair) for i, pair in enumerate(descriptors)))


def long(*descriptors):
    return binary(len(descriptors), b"".join(row(i, long=pair) for i, pair in enumerate(descriptors)))


def text(**changes):
    content = ascii_table()
    for name, value in changes.items():
        at = content.index(name.ljust(8).encode() + b"=")
        content = content[:at] + card(name, value).encode() + content[at + 80 :]
    return image(3) + content


BROKEN = {
    "nothing": binary(),
    "lengths": short((-1, 0), (0, 0), (2**31 - 1, 0), (1, 0)),
    "offsets": short((1, -4), (1, 96), (1, 97), (1, 100), (1, 10**6), (1, 2**31 - 1)),
    "long lengths": long((-1, 0), (2**63 - 1, 0), (2**61, 0), (2**62 - 1, 0), (1, 0)),
    "long offsets": long((1, -4), (1, -200), (1, 2**63 - 1), (1, 2**62), (1, -(2**63)), (1, 10**6), (-1, 0)),
    "heap within the rows": binary(THEAP=20),
    "heap behind a gap": binary(THEAP=200),
    "heap before the table": binary(THEAP=-100),
    "heap at 2^40": binary(THEAP=2**40),
    "no heap": binary(PCOUNT=0),
    "large heap": binary(PCOUNT=10**6),
    "heap of 2^62": binary(PCOUNT=2**62),
    "negative heap": binary(PCOUNT=-100),
    "repeat of 2^40": binary(TFORM1="'1099511627776J'"),
    "row with a repeat of 2^40": binary(TFORM1="'1099511627776J'", NAXIS1=2**42 + 29),
    "repeat of 2^63": binary(TFORM1="'9223372036854775807J'"),
    "repeat of 10^20": binary(TFORM1="'99999999999999999999J'"),
    "2^63 bits": binary(TFORM1="'9223372036854775807X'"),
    "wide row": binary(NAXIS1=40),
    "narrow row": binary(NAXIS1=10),
    "no row": binary(NAXIS1=0),
    "many rows": binary(NAXIS2=1000),
    "rows up to 2^40": binary(NAXIS2=2**40),
    "texts of 0": binary(TFORM4="'5A0'"),
    "texts of 9": binary(TFORM4="'5A9'"),
    "negative dimension": binary(TDIM4="'(-5,3)'"),
    "large dimension": binary(TDIM4="'(9,3)'"),
    "missing column": binary(TFIELDS=5),
    "fewer columns": binary(TFIELDS=3),
    "wrong format": binary(TFORM1="'H'"),
    "scale of 0": binary(TSCAL1=0.0, TZERO1=5),
    "cut in the heap": binary(rows=200, heap=10000)[:-2880],
    "cut in the rows": binary(rows=2000, heap=10000)[:-14400],
    "cut within a block": binary(rows=2000, heap=10000)[:-14000],
    "ASCII": text(),
    "start behind the row": text(TBCOL2=100),
    "start of 0": text(TBCOL2=0),
    "negative start": text(TBCOL2=-5),
    "start of 2^40": text(TBCOL2=2**40),
    "same start": text(TBCOL2=1),
    "end behind the row": text(TFORM2="'F9.2'"),
    "width of 10^9": text(TFORM2="'F999999999.2'"),
    "no width": text(TFORM2="'F0.2'"),
    "many decimals": text(TFORM2="'F6.99999'"),
    "ASCII row of 2^40": text(NAXIS1=2**40),
    "many ASCII rows": text(NAXIS2=1000),
}


@pytest.mark.parametrize("name", BROKEN)
def test_reading(tmp_path, name):
    """What CFITSIO reads, we read, and we fail when it does."""
    with Both(tmp_path, BROKEN[name], READONLY, messages=False) as both:
        both.ffmahd(2, None)
        if both.status:
            return
        if name not in ("heap at 2^40", "heap before the table"):  # CFITSIO expects the next HDU there, and we find it.
            both.members()
        [rows] = both.ffgnrw(Out(c_long))
        [columns] = both.ffgncl(Out(c_int))
        for number in range(1, columns + 1):
            [code, _, _] = both.ffgtclll(number, Out(c_int), Out(c_longlong), Out(c_longlong))
            for at in {*range(1, 8), rows, rows + 1}:
                if code < 0 and at <= rows:
                    both.ffgdessll(number, at, 1, Out(c_longlong), Out(c_longlong), only_good=True)
        for at in 1, 5, rows:
            both.ffgtbb(at, 1, 30, Out(ctypes.c_ubyte, 30), only_good=True)


@pytest.mark.parametrize("name", ["NAXIS1", "NAXIS2", "PCOUNT", "TFIELDS"])
@pytest.mark.parametrize("change", [("ffirow", 1, 2), ("ffdrow", 1, 2), ("ffdcol", 1)])
def test_numbers_without_a_value(tmp_path, name, change):
    """A table can be read when the header does not say these numbers, but not always changed."""
    content = image(3) + ascii_table()
    at = content.index(name.encode(), 5760)
    content = content[:at] + f"{name:8}=".ljust(80).encode() + content[at + 80 :]
    with Both(tmp_path, content, messages=False) as both:
        both.ffmahd(2, None)
        if name == "NAXIS1" and change[0] == "ffdcol":
            return  # Both refuse, with different statuses.
        getattr(both, change[0])(*change[1:])


@pytest.mark.parametrize("place", [(0, 10**6), (3, 10**6), (3, -4), (-1, 0)])
def test_rows_are_deleted_although_an_array_is_nowhere(tmp_path, place):
    """The heap stays as it is then, and the other rows are right."""
    with Both(tmp_path, short((1, 0), (2, 8), (3, 16), place, (4, 28))) as both:
        both.ffmahd(2, None)
        both.ffdrow(2, 1)
        assert both.status == 264
        both.members()


class Changed:
    """The table in a file, open for writing in this library alone. CFITSIO does not survive what is done here."""

    def __init__(self, path, content):
        path.write_bytes(content)
        self.path, self.functions, self.handle = path, libraries()[1].functions, c_void_p()
        self.functions.ffdkopn(byref(self.handle), str(path).encode(), READWRITE, byref(c_int()))
        assert self.ffmahd(2, None) == 0

    def __getattr__(self, name):
        def call(*arguments):
            status = c_int()
            getattr(self.functions, name)(self.handle, *arguments, byref(status))
            libraries()[1].messages()
            return status.value

        return call

    def close(self):
        assert self.ffclos() == 0
        return self.path.read_bytes()


def test_a_number_in_a_field_of_a_terabyte(tmp_path):
    content = text(NAXIS1=2**41, TBCOL2=9, TFORM2="'F2000000000000.2'", NAXIS2=1)
    table = Changed(tmp_path / "file.fits", content)
    assert table.ffpcl(82, 2, 1, 1, 1, byref(c_double(1.5))) == 236


def test_rows_without_bytes_have_no_end(tmp_path):
    """Closing a table looks at every row for its longest array."""
    content = binary(10**18, b" ", 2880, NAXIS1=0, TFIELDS=1, TFORM1="'0PE'")
    assert len(Changed(tmp_path / "file.fits", content).close()) == len(content)


@pytest.mark.parametrize("start", [100, 1, -200])
def test_a_wrong_start_of_the_heap_costs_no_rows(tmp_path, start):
    """The record behind the data is filled up when a table is closed. CFITSIO begins where THEAP says."""
    content = binary(40, heap=0, THEAP=start)
    assert Changed(tmp_path / "file.fits", content).close() == content


@pytest.mark.parametrize(("name", "change"), [("ffirow", (1, 2)), ("ffdrow", (1, 2)), ("ffdcol", (1,))])
@pytest.mark.parametrize("counted", [3100, 100, 0])
def test_a_gap_before_the_heap(tmp_path, name, change, counted):
    """The standard counts it in PCOUNT. CFITSIO does not, and so looks for the next HDU too far behind."""
    rows, last, heap = b"".join(map(row, range(5))), image(4, primary=False), 100 * (counted > 0)
    content = binary(5, rows + b"?" * 3000, heap, THEAP=len(rows) + 3000, PCOUNT=counted) + last
    table, count = Changed(tmp_path / "file.fits", content), c_int()
    assert getattr(table, name)(*change) == 0
    assert table.ffthdu(byref(count)) == 0
    assert count.value == 3
    changed = table.close()
    assert changed.endswith(last)
    with fits.open(io.BytesIO(changed)) as file:
        assert len(file) == 3
        # What the gap took is free again, whoever has counted it.
        assert file[1].header["PCOUNT"] < 2880
    if name != "ffdrow":  # which removes from the heap what no row points to
        assert bytes(range(heap)) in changed


NUMBERS = (0, 1, 2, 7, 100, -1, 2**20, 2**31 - 1, 2**31, 2**40, 2**62, 2**63 - 1)


@pytest.fixture
def no_large_files():
    """Damaged numbers can ask for arrays of many GB. Writing them fails, as on a disk that is full."""
    limits = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (2**28, limits[1]))
    yield
    resource.setrlimit(resource.RLIMIT_FSIZE, limits)


@pytest.mark.usefixtures("no_large_files")
@pytest.mark.parametrize("seed", range(300))
def test_anything(tmp_path, seed):
    """Our library neither stops nor takes long, whatever it is asked to do with a table that is damaged anywhere."""
    dice, call = random.Random(seed), libraries()[1].functions
    forms = dice.choice([("J", "3E", "PB(9)"), ("7A", "1QE", "12X"), ("PB(9)", "J", "1QE", "3E")])
    content = dice.choice([table(dice.choice([0, 1, 5, 300]), forms, dice.choice([0, 40, 3000])), ascii_table(30)])
    content = image(3) + content + dice.choice([b"", ascii_table(), table(3)])
    # Sizes that cannot be read only waste time and room on the disk.
    content = bytearray(damage(content, dice, NUMBERS if seed % 2 else (0, 1, 7, 100)))
    for _ in range(dice.choice([0, 1, 20])):
        at, size = dice.randrange(5760, len(content) - 8), dice.choice([4, 8])
        content[at : at + size] = (dice.choice(NUMBERS) % 256**size).to_bytes(size)
    path = tmp_path / "file.fits"
    path.write_bytes(content[: dice.choice([len(content)] * 5 + [dice.randrange(len(content))])])

    handle, status = c_void_p(), c_int(0)
    call.ffdkopn(byref(handle), bytes(path), READWRITE if seed % 2 == 0 else READONLY, byref(status))
    call.ffcmsg()
    if status.value:
        return
    room = (c_double * 10000)()
    for step in range(60):
        rows, status = c_long(0), c_int(0)
        if step % 20 == 0:
            call.ffmahd(handle, dice.choice([2, 2, 3]), None, byref(status))
        call.ffgnrw(handle, byref(rows), byref(status))
        column, count = dice.randint(0, 5), dice.choice([0, 1, 5, 50, 1000, 5000])
        row = dice.choice([0, 1, 2, 5, rows.value, rows.value + 1, dice.choice(NUMBERS)])
        first = dice.choice([1, 1, 1, 2, 5, 0, dice.choice(NUMBERS)])
        code = dice.choice([1, 11, 12, 14, 20, 21, 30, 31, 40, 41, 42, 80, 81, 82, 83, 163, 7])
        width, status = min(count, 100), c_int(0)
        match dice.randrange(12):
            case 0 | 1:
                call.ffpclu(handle, column, min(row, 10**5), first, count, byref(status))
            case 2 | 3 | 4:
                call.ffpcn(handle, code, column, min(row, 10**5), first, count, room, room, byref(status))
            case 5:
                call.ffgdessll(handle, column, row, count, room, byref(room, 40000), byref(status))
            case 6:
                call.ffgtbb(handle, row, first, count, room, byref(status))
            case 7:
                call.ffpcl(handle, code, column, min(row, 10**5), first, count, room, byref(status))
            case 8:
                call.ffirow(handle, row, width, byref(status))
            case 9:
                call.ffdrow(handle, row, count, byref(status))
            case 10 | 11:
                call.ffdcol(handle, column, byref(status))
    call.ffclos(handle, byref(c_int(0)))
    call.ffcmsg()
