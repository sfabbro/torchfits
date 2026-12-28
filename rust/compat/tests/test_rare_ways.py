"""What programs do rarely: bytes written over a header, rows longer than any buffer, descriptors at their limits,
formats that are no arrays any more, names that are blank or very long, and calls that ask for what is not there."""

import os
import random
import resource
import struct
from ctypes import byref, c_int, c_long, c_longlong, c_short, c_ubyte, c_void_p

import pytest
from both import READWRITE, Both, Differs, Out, Text, libraries
from test_broken_tables import binary, long
from test_files import FILE, ascii_table, card, header, image, look, padded, table
from test_trouble import Ours


def test_bytes_over_a_header(tmp_path):
    """Whoever writes bytes into a header by their place finds the new cards there."""
    for seed in range(60):
        random_ = random.Random(seed)
        cards = [(f"KEY{i}", i) for i in range(random_.choice([3, 40]))]
        content = image(4, 5) + image(3, primary=False, cards=cards) + table()
        both = Both(tmp_path / str(seed), content)
        both.ffmahd(2, None)
        start, last = content.index(b"KEY0 "), 80 * len(cards)
        for number in range(3):
            first = random_.randrange(last - 80)
            if random_.random() < 0.5:
                first -= first % 80
            some = "".join(card(f"NEW{number}{i}", i * 7) for i in range(random_.randrange(1, 9)))
            some = some[: last - first]
            both.ffmbyt(start + first, 0)
            both.ffpbyt(len(some), some.encode())
            for name in [f"NEW{number}0", "KEY0", "KEY2", f"NEW{number}1", "NONE"]:
                both.ffgky(41, name, Out(c_long), Text(73), only_good=True)
            look(both)
        both.ffuky(41, "KEY1", Out(c_long, start=c_long(5)), "a comment")
        both.ffrdef()
        look(both)
        both.close()


@pytest.mark.parametrize("behind", [b"", ascii_table()])
def test_columns_of_very_long_rows(tmp_path, behind):
    """Each row is moved on its own when it is longer than what is moved at once."""
    widths = [4, 300_000, 9, 270_000]
    forms = ["J", f"{widths[1]}B", "9A", f"{widths[3]}B"]
    lines = ["XTENSION= 'BINTABLE'", ("BITPIX", 8), ("NAXIS", 2), ("NAXIS1", sum(widths)), ("NAXIS2", 3), ("PCOUNT", 0)]
    lines += [("GCOUNT", 1), ("TFIELDS", 4)]
    for i, form in enumerate(forms, 1):
        lines += [f"TTYPE{i}  = 'c{i}'", f"TFORM{i}  = '{form}'"]
    content = image(3) + header(*lines) + padded(random.Random(1).randbytes(3 * sum(widths))) + behind
    for change in (
        lambda both: both.ffdcol(2),
        lambda both: both.ffdcol(4),
        lambda both: (both.ffdcol(3), both.ffdcol(1)),
        lambda both: both.ffdrow(2, 1),
        lambda both: both.ffirow(1, 2),
    ):
        both = Both(tmp_path, content)
        # To insert blocks, CFITSIO looks at all HDUs behind this one.
        both.leaves_out = {"maxhdu"}
        both.ffmahd(2, None)
        change(both)
        look(both)
        both.close()


def test_lengths_of_the_longest_arrays(tmp_path):
    """The number behind P or Q becomes right when an HDU is left, whatever else its format says by then."""
    nine = Out(c_long, start=c_long(9))
    contents = {"right": image(3) + table(300, heap=3000), "none": image(3) + table(0, heap=0), "no number": binary()}
    contents["zeros"] = image(3) + table(5, heap=0)
    # CFITSIO writes it as a double.
    contents["damaged"] = long((2**62 + 12345, 3), (1, 0))
    changes = {
        "nothing": [],
        "another column has arrays": [("ffmkys", "TFORM1", "PJ(3)", None)],
        "a format is long": [("ffukls", "TFORM2", "P" + "J" * 60 + "(3)", None)],
        "no array any more": [("ffmkys", "TFORM3", "2J", None)],
    }
    for place, content in contents.items():
        for change, calls in changes.items():
            both = Both(tmp_path / place / change, content)
            both.ffmahd(2, None)
            for name, *arguments in calls:
                getattr(both, name)(*arguments)
            both.ffpcl(41, 1, 1, 1, 1, nine)
            for number in (1, 2):
                both.ffmahd(number, None)
            both.call("ffclos")
            try:
                both.compare_files()
            except Differs as error:
                raise AssertionError(f"{place}, {change}: {error}") from None
    # CFITSIO writes a second END behind the file when a format has gone.
    for change in (("ffdkey", b"TFORM2"), ("ffmkyj", b"TFORM2", 5, None)):
        path = tmp_path / "file.fits"
        path.write_bytes(contents["right"])
        ours = Ours(path)
        assert [ours.ffmahd(2, None), getattr(ours, change[0])(*change[1:])] == [0, 0]
        assert ours.ffpcl(41, 1, 1, 1, 1, byref(c_long(9))) == 0
        assert ours.ffmahd(1, None) > 0
        assert ours.messages
        ours.ffclos()
        found = bytearray(contents["right"])
        found[8640:8644] = (9).to_bytes(4)
        assert path.read_bytes()[8640:] == found[8640:]


def test_descriptors_at_their_limits(tmp_path):
    """Arrays behind a very large heap, whose place has no room in 32 bits, and formats with room for no descriptor."""
    longest = resource.getrlimit(resource.RLIMIT_FSIZE)[0]
    for heap in (2**31 - 9, 2**31, 2**32 - 40, 2**32 - 4, 2**32, 2**40):
        # Somebody can have a limit for this process, so that a mistake does not fill the disk.
        for column in (2, 3) if longest < 0 or heap < longest - 2**20 else ():
            both = Both(tmp_path / str(heap), binary(4))
            both.call("ffclos")
            for path in both.paths:
                # The heap is a hole in the file.
                content = path.read_bytes().replace(card("PCOUNT", 100).encode(), card("PCOUNT", heap).encode())
                path.write_bytes(content)
                os.truncate(path, -(-(len(content) + heap) // 2880) * 2880)
            both.open()
            both.ffmahd(2, None)
            both.ffpcl(41, column, 2, 1, 5, Out(c_long, 5, start=struct.pack("=5q", *range(5))))
            both.ffgdessll(column, 1, 4, Out(c_longlong, 4), Out(c_longlong, 4))
            # CFITSIO has a longer heap also after an error.
            both.leaves_out = {"heapsize", "logfilesize", "headstart"}
            both.members()
            both.call("ffclos")
            for path in both.paths:
                path.unlink()
    for form in ("0PJ", "0QJ(5)"):
        path = tmp_path / "file.fits"
        path.write_bytes(binary(4, TFORM2=f"'{form}'", NAXIS1=25))
        before, room = path.read_bytes(), (c_longlong * 4)()
        ours = Ours(path)
        assert ours.ffmahd(2, None) == 0
        # CFITSIO takes the bytes of the next column for a descriptor.
        assert ours.ffgdessll(2, 1, 1, room, room) == 308
        assert ours.messages == [b"this column has no room for descriptors"]
        assert ours.ffpcl(41, 2, 1, 1, 1, room) == 308
        ours.ffclos()
        assert path.read_bytes()[8640:8840] == before[8640:8840]


def test_counts_below_zero(tmp_path):
    for content in (binary(), image(3) + ascii_table()):
        # Some messages of CFITSIO have other numbers than those that the caller gave.
        both = Both(tmp_path, content, messages=False)
        both.ffmahd(2, None)
        for column in (1, 2, 3):
            for count in (-1, 0, -(2**40)):
                both.ffpclu(column, 1, 1, count)
                both.ffpcl(41, column, 1, 1, count, Out(c_long, 2), only_good=True)
        both.close()


def test_letters_that_no_card_can_have(tmp_path):
    both = Both(tmp_path, image(3))
    for code in [*range(1, 32), *range(127, 256)]:
        letter = bytes([code])
        both.ffprec(b"KEY     = 5 / a " + letter + b" b")
        both.ffprec(b"KE" + letter + b"     = 5")
        both.ffpky(41, letter + b"KEY", Out(c_long, start=c_long(5)), b"a" + letter)
        both.ffpkls("NAME", b"a" + letter, None)
        both.ffpcom(b"a" + letter + b"b")
    both.close()


def test_cards_that_are_not_there(tmp_path):
    both = Both(tmp_path, image(3, cards=[("KEY", 1), ("KEY", 2), ("OTHER", 3), ("KEY", 4)]))
    for number in (0, -1, 9, 10, 5):
        both.ffgrec(number, Text(81), only_good=True)
        if number >= 0:
            both.ffgkyn(number, Text(81), Text(81), Text(81), only_good=True)
    for name in ("KEY", "KEY", "KEY", "KEY", "NEW", "KEY*", "OTHER"):
        both.ffmkyj(name, 5, "&")
        both.ffmkys(name, "text", None)
        both.ffdkey(name)
        both.ffgkey(name, Text(81), Text(81), only_good=True)
        look(both)
    both.close()


def test_a_mark_behind_the_last_record(tmp_path):
    """Some systems wrote one byte behind the file. It is no reason to stop when the rows have moved already."""
    calls = [("ffiblk", 1, 1), ("ffiblk", 3, 0), ("ffirow", 1, 400), ("ffdrow", 1, 2), ("ffdrow", 1, 200)]
    calls += [("ffdcol", 2), ("ffdcol", 3)]
    for i, behind in enumerate([b"", ascii_table()]):
        for mark in (b"", b"\n", b"\0", b" ", b"x"):
            for k, call in enumerate(calls):
                both = Both(tmp_path / f"{i}{mark.hex()}{k}", image(3) + table(300, heap=3000) + behind + mark)
                both.ffmahd(2, None)
                # What cannot be there gives another number of messages.
                both.compares_messages = mark != b"x"
                getattr(both, call[0])(*call[1:])
                try:
                    both.close()
                except Differs as error:
                    raise AssertionError(f"{mark}, {call}: {error}") from None


def test_names_that_name_nothing(tmp_path):
    both = Both(tmp_path)
    for name in ("", " ", "   ", "x" * 1024, "x" * 1025, "x" * 5000, "!", "! "):
        both.compares_messages = len(name) < 100
        both.start("ffopentest", name, READWRITE)
        assert both.status
        if name.strip("! "):
            continue
        both.start("ffinit", name)
        assert both.status


def test_the_home_of_the_user(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "file.fits").write_bytes(FILE)
    both = Both(tmp_path)
    both.start("ffopentest", "~/file.fits", READWRITE)
    both.ffthdu(Out(c_int))
    both.call("ffclos")
    ours = libraries()[1].functions
    handle, status = c_void_p(), c_int()
    ours.ffinit(byref(handle), b"~/new.fits", byref(status))
    assert status.value == 0 and os.path.exists(tmp_path / "new.fits")
    ours.ffclos(handle, byref(status))
    libraries()[1].messages()


def test_many_pixels_in_memory(tmp_path):
    """The section of an image is a file in memory. It gets new pixels as one on the disk does."""
    count = 300_000
    pixels = Out(c_short, count, start=struct.pack(f"={count}h", *(i * 7 % 30_000 - 9 for i in range(count))))
    both = Both(tmp_path, image(1010, 310))
    both.call("ffclos")
    both.start("ffopentest", "{}[1:1000,5:304]", READWRITE)
    for threads, first in (1, 1), (4, 1), (4, 100_001):
        both.fits_write_pixels(21, first, count - first + 1, pixels, threads, None, None)
        [_, start, _] = both.ffghadll(Out(c_longlong), Out(c_longlong), Out(c_longlong))
        both.ffmbyt(start, 0)
        [found] = both.ffgbyt(2 * count, Out(c_ubyte, 2 * count))
        right = pixels.make()[: count - first + 1]
        assert bytes(found[2 * (first - 1) :]) == struct.pack(f">{len(right)}h", *right)
    both.call("ffclos")
