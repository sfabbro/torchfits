"""Names of files: what they ask for, packed files, and files that are created by name."""

import bz2
import ctypes
import gzip
import random
import subprocess
from ctypes import byref, c_int, c_longlong, c_void_p
from pathlib import Path

import pytest
from both import READONLY, READWRITE, Both, File, Out, Text, libraries, members
from test_files import ascii_table, image, look, table

FILE = (
    image(3, 5)
    + image(4, 4, primary=False, cards=["EXTNAME = 'SCI     '", ("EXTVER", 1)])
    + table(cards=["EXTNAME = 'SCI     '", ("EXTVER", 2)])
    + ascii_table(cards=["EXTNAME = 'two words'"])
    + image(2, primary=False, cards=["EXTNAME = 'PRIMARY '", ("EXTVER", 1)])
)
NAMES = [
    "",
    "   ",
    "{}",
    " {}",
    "{} ",
    "file://{}",
    "file:{}",
    "{}.no",
    "{}.no[1]",
    "nowhere://{}",
    "/a/very/long/path://{}",
]
NAMES += [f"{{}}+{number}" for number in ["", "0", "2", "5", "00003", "12345", "123456", "2x"]]
NAMES += [
    f"{{}}[{text}]"
    for text in """0|1| 2 |4|5|99999|100000|99999999999999999999|1x|1.5||  |,|,2|,2,b|#|1#|SCI|sci|SCI,1|SCI,2|sci,3|
        SCI:2|SCI,1,i|SCI,1,b|SCI, 2, BINTABLE|SCI,2,t|two words,0,table|two words,,a|SCI,-1|SCI,+1|SCI,1x|SCI,x|
        SCI,1,z|SCI 1|SC*|S?I,2|SCI#|PRIMARY|primary |P|p,1|PRIMARY,1|no|no,1|no,1,i|no,1,t|
        no,1,b""".replace("\n        ", "").split("|")
]
NAMES += ["{}[" + "x" * 70 + "]", "{}[" + "x" * 71 + "]", "{}[" + "x" * 1100 + "]", "{}[1", "{}[1] ", "{}[", "{} [1]"]
NAMES += ["{}" + "x" * 1100, "x" * 1100]


@pytest.mark.parametrize("mode", [READONLY, READWRITE])
@pytest.mark.parametrize("name", NAMES, ids=lambda name: name[:40] or "blank")
def test_names(tmp_path, name, mode):
    both = Both(tmp_path, FILE, READONLY)
    both.close()
    both.start("ffopentest", name, mode)
    if both.status == 0:
        both.ffflnm(Text(1025))
        look(both)
        both.close()


ASKS_FOR_MORE = [
    "[1][X > 3]",
    "[SCI,2][col X]",
    "[bin X]",
    "[1][pix X/2]",
    "[compress R]",
    "(copy.fits)",
    "(copy.fits)[1]",
]
ASKS_FOR_MORE += [
    "[1](copy.fits)",
    "[SCI,2;X(3)]",
    "[X=3]",
    "[@rows.txt]",
    "[gtifilter()]",
    "[1:3,1:3][col X]",
    "[a b][c]",
]


@pytest.mark.parametrize("more", ASKS_FOR_MORE)
def test_names_that_ask_for_more_than_there_is(tmp_path, more):
    """What this library does not do is an error that says so, and nothing is created."""
    path = tmp_path / "file.fits"
    path.write_bytes(FILE)
    status, messages = open_ours(f"{path}{more}")
    assert status == 125, messages
    assert b"names c" in messages[0], messages
    assert [entry.name for entry in tmp_path.iterdir()] == ["file.fits"]


@pytest.mark.parametrize(
    "name", ["-", "- [1]", "mem://x", "http://x.org/x.fits", "ftp:x", "shmem:h1", "root://x/y", "x.imh"]
)
def test_drivers_that_are_missing(name):
    status, messages = open_ours(name)
    assert status == (125 if name == "x.imh" else 124), messages


def open_ours(name):
    library = libraries()[1]
    handle, status = c_void_p(1), c_int(0)
    library.functions.ffopentest(10, byref(handle), str(name).encode(), READONLY, byref(status))
    assert (handle.value is None) == (status.value != 0)
    answer = status.value, library.messages()
    if handle.value is not None:
        library.functions.ffclos(handle, byref(status))
    return answer


def compress(data, bits=16, clears=False):
    """What the old tool of this name makes: numbers of 9 bits and more, in groups of eight. When all numbers are used,
    it goes on with them, or begins again."""
    out, group, width, free = bytearray([0x1F, 0x9D, 0x80 | bits]), [], 9, 257
    known, word = {bytes([i]): i for i in range(256)}, b""

    def write(whole):
        number = sum(code << i * width for i, code in enumerate(group))
        out.extend(number.to_bytes(width if whole else -(-len(group) * width // 8), "little"))
        group.clear()

    for i in range(len(data)):
        longer = word + data[i : i + 1]
        if longer in known:
            word = longer
            continue
        group.append(known[word])
        is_full = free >= 1 << width and width < bits
        if len(group) == 8 or is_full:
            write(whole=True)
        width += is_full
        if free < 1 << bits:
            known[longer] = free
            free += 1
        elif clears:
            group.append(256)
            write(whole=True)
            known, width, free = {bytes([i]): i for i in range(256)}, 9, 257
        word = data[i : i + 1]
    group.append(known[word])
    write(whole=False)
    return bytes(out)


CONTENT = FILE + image(100, 90, primary=False, data=random.Random(1).randbytes(18000)) + table(400, heap=30000)
# How packed files can look, with the ending that CFITSIO needs to see.
PACKED = {
    "gzip": (".gz", gzip.compress(CONTENT)),
    "bzip2": (".bz2", bz2.compress(CONTENT)),
    "compress": (".Z", compress(CONTENT)),
    "compress with 12 bits": (".Z", compress(CONTENT, 12)),
    "compress with 10 bits that begins again": (".Z", compress(CONTENT, 10, clears=True)),
}


def walk(both, most=9):
    """Compare all HDUs with their data."""
    [count] = both.ffthdu(Out(c_int), only_good=True)
    for number in range(1, min(count, most) + 1):
        both.ffmahd(number, Out(c_int), only_good=True)
        look(both)
        [_, data, end] = both.ffghadll(Out(c_longlong), Out(c_longlong), Out(c_longlong))
        for at in range(data, end, 20000):
            both.ffmbyt(at, 0)
            if both.status == 0:
                size = min(20000, end - at)
                both.ffgbyt(size, Out(ctypes.c_char, size), only_good=True)


def test_compress():
    """The packer of these tests is right."""
    for kind, (_, packed) in PACKED.items():
        if kind.startswith("compress"):
            tool = subprocess.run(["gzip", "-dc"], input=packed, capture_output=True, check=True)
            assert tool.stdout == CONTENT, kind


@pytest.mark.parametrize("kind", PACKED)
def test_packed_files(tmp_path, kind):
    ending, packed = PACKED[kind]
    with Both(tmp_path, packed, READONLY, name="file.fits" + ending) as both:
        both.ffflnm(Text(1025))
        walk(both)
    both.open(READWRITE)
    both.open(READONLY, "{}[SCI,2]")
    both.ffghdn(Out(c_int))
    both.close()


@pytest.mark.parametrize("kind", PACKED)
def test_packed_files_that_are_cut(tmp_path, kind):
    """What is there can be read, as in any other file that is cut."""
    ending, packed = PACKED[kind]
    for length in range(2, 5):
        path = tmp_path / f"{length}{ending}"
        path.write_bytes(packed[:length])
        assert open_ours(path)[0] == 414
    if kind == "bzip2":  # CFITSIO loses up to 8 KB that are there
        path.write_bytes(packed[:-1])
        assert contents(path) == CONTENT
        return
    for length in [len(packed) // 2, len(packed) - 9, len(packed) - 4, len(packed) - 1]:
        both = Both(tmp_path, packed[:length], READONLY, name="file.fits" + ending)
        if both.status == 0:
            walk(both)
        both.close()


PARTS = [CONTENT[:7000], CONTENT[7000:20000], CONTENT[20000:]]
BETTER = {
    "gzip in several members": b"".join(map(gzip.compress, PARTS)),  # as bgzip makes them
    "bzip2 in several members": b"".join(map(bz2.compress, PARTS)),  # as pbzip2 makes them
    "gzip with something behind it": gzip.compress(CONTENT) + b"junk",
    "bzip2 with something behind it": bz2.compress(CONTENT) + bytes(1000),
    "gzip with a file name": gzip.compress(CONTENT)[:3]
    + b"\x08"
    + gzip.compress(CONTENT)[4:10]
    + b"x.fits\0"
    + gzip.compress(CONTENT)[10:],
}


@pytest.mark.parametrize("name", BETTER)
@pytest.mark.parametrize("ending", ["gz", "bz2", "Z", "fits"])
def test_packed_files_that_cfitsio_does_not_read(tmp_path, name, ending):
    """It takes the first of several members for all, and believes the ending of the name."""
    plain, packed = tmp_path / "plain.fits", tmp_path / f"file.{ending}"
    plain.write_bytes(CONTENT)
    packed.write_bytes(BETTER[name])
    assert contents(packed) == contents(plain) == CONTENT


def contents(name):
    """All bytes of a file as this library sees it."""
    functions, handle, status = libraries()[1].functions, c_void_p(), c_int(0)
    functions.ffopentest(10, byref(handle), str(name).encode(), READONLY, byref(status))
    size = members(handle.value, File)["logfilesize"]
    room = ctypes.create_string_buffer(size)
    functions.ffmbyt(handle, 0, 0, byref(status))
    functions.ffgbyt(handle, size, room, byref(status))
    functions.ffclos(handle, byref(status))
    assert status.value == 0
    return room.raw


@pytest.mark.parametrize("kind", PACKED)
def test_packed_files_that_are_damaged(tmp_path, kind):
    chance, (ending, packed) = random.Random(kind), PACKED[kind]
    for _ in range(40):
        damaged = bytearray(packed)
        for _ in range(chance.choice([1, 1, 1, 30])):
            damaged[chance.randrange(3, len(packed))] = chance.randrange(256)
        path = tmp_path / f"file{ending}"
        path.write_bytes(damaged)
        status, messages = open_ours(path)
        assert status in (0, 414) or messages[0].startswith(b"ffopen could not interpret"), (status, messages)


@pytest.mark.parametrize("ending", ["", ".gz", ".bz2", ".Z", ".z", ".zip", "-z", "-gz"])
@pytest.mark.parametrize("mode", [READONLY, READWRITE])
def test_endings_that_a_name_lacks(tmp_path, ending, mode):
    """CFITSIO finds x.fits.gz also as x.fits, whether it is packed or not."""
    pack = {".bz2": bz2.compress, ".Z": compress}.get(ending, gzip.compress)
    for content in [FILE, pack(FILE)]:
        both = Both(tmp_path / str(len(content)), content, READONLY, name="file.fits" + ending)
        both.close()
        for i in range(2):
            both.paths[i] = both.paths[i].with_name("file.fits")
        for name in ["{}", "{}[1]"]:
            both.open(mode, name)
            if both.status == 0:
                both.ffflnm(Text(1025))
                both.ffghdn(Out(c_int))
                both.ffgiprll(9, Out(c_int), Out(c_int), Out(c_longlong, 9), only_good=True)
                both.close()


NEW = [
    ("", "file.fits"),
    ("", "file.fits.gz"),
    ("", "file.fits.gz "),
    ("", "a.gz.fits.gz"),
    ("", "a.gz.fits"),
    ("!", "file.fits"),
]
NEW += [
    ("!", "file.fits.gz"),
    (" ", "file.fits"),
    (" ! ", "file.fits"),
    ("file://", "file.fits.gz"),
    ("!file://", "file.fits"),
]
NEW += [
    ("", "no/file.fits"),
    ("", "no/file.fits.gz"),
    ("nowhere://", "file.fits"),
    ("/a/very/long/path://", "file.fits"),
]
NEW += [("", "x" * 1100), ("!", "x" * 300)]


@pytest.mark.parametrize("before, name", NEW)
@pytest.mark.parametrize("is_there", [False, True])
def test_new_files(tmp_path, before, name, is_there):
    both = Both(tmp_path, name="file")
    both.paths = [path.parent / name for path in both.paths]
    if is_there and len(name) < 100 and "/" not in name:
        for path in both.paths:
            path.write_bytes(b"x" * 5000)
    both.create(before + "{}")
    if both.status == 0:
        both.members()
        both.ffflnm(Text(1025))
        for i in range(0, 2880, 80):
            text = FILE[i : i + 80].decode()
            if text.strip() != "END":
                both.ffprec(text)
        both.ffrdef()
        [_, data, end] = both.ffghadll(Out(c_longlong), Out(c_longlong), Out(c_longlong))
        both.ffmbyt(data, 1)
        both.ffpbyt(end - data, bytes(range(200)) * ((end - data) // 200 + 1))
        both.ffflsh(0)
        both.members()
        both.ffflus()
        walk(both)
    if len(name) < 100:
        both.close()


@pytest.mark.parametrize("name", ["", "  ", "!", "! ", "-", "stdout", "STDOUT", "!-", "root://x/y"])
def test_new_files_without_a_name(name):
    both = Both()
    both.paths = [Path("x"), Path("x")]
    if name.strip("!") in ["-", "stdout", "STDOUT"]:
        assert create_ours(name) == 124
    else:
        both.start("ffinit", name)


@pytest.mark.parametrize("more", ["(template.txt)", "[compress R]", "[1]", "("])
def test_new_files_that_ask_for_more_than_there_is(tmp_path, more):
    assert create_ours(f"!{tmp_path}/x.fits{more}") == 125
    assert not list(tmp_path.iterdir())


def create_ours(name):
    functions, handle, status = libraries()[1].functions, c_void_p(1), c_int(0)
    functions.ffinit(byref(handle), name.encode(), byref(status))
    assert (handle.value is None) == (status.value != 0)
    libraries()[1].messages()
    return status.value
