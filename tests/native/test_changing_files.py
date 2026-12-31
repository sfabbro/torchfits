"""Files that another program writes to while somebody reads them. What comes out is one of its versions, or an
error."""

import os
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import pytest

import torchfits
from torchfits import _native

torch = pytest.importorskip("torch")
if sys.platform == "linux":
    import fcntl

needs_marks = pytest.mark.skipif(sys.platform != "linux", reason="only Linux has such locks")

# Cut the file off at any place and restore it, or write the other version over it, or give its name to that in one of
# four ways, all the time. Where a change takes long, some of the pauses are longer as well, and on a server, where the
# time of a file can come from the clock of another machine: nobody gets anything from a file that never rests.
WRITER = """
import os, random, sys, time
path, how, *versions = sys.argv[1:]
versions = [open(version, "rb").read() for version in versions]
size, turn, draw = len(versions[0]), 0, random.Random(1)
file = os.open(path, os.O_RDWR)
is_far = os.fstat(file).st_blksize >= 1 << 20 or "a" in os.environ.get("OLD_SYSTEM", "")
print("go", flush=True)
while True:
    start = time.perf_counter()
    if how == "cut":
        at = draw.randrange(size // 3, size)
        os.ftruncate(file, at)
        os.pwrite(file, versions[0][at:], at)
    elif how == "name":
        turn += 1
        version = (turn + turn // 4) % 2
        if turn % 4 == 1:
            open(path + ".new", "wb").write(versions[version])
        elif turn % 4 == 2:  # This is our own file, and no link.
            with open(path, "wb", 0) as again:
                for at in range(0, size, 60_000):
                    again.write(versions[version][at:at + 60_000])
        else:
            [os.symlink, os.link][turn % 4 == 3](sys.argv[3 + version], path + ".new")
        if turn % 4 != 2:
            os.replace(path + ".new", path)
        if turn % 4 == 1:
            time.sleep(0.01)  # Readers trust a file that is only some milliseconds old: nobody writes over it so soon.
    else:
        turn = 1 - turn
        os.pwrite(file, versions[turn], 0)
    took = time.perf_counter() - start
    time.sleep(draw.random() * draw.choice([1e-4, 1e-4, 5e-3, max(20 * took, 5e-2 * is_far)]))
"""
HEIGHT, WIDTH, ROWS = 300, 200, 3000
LONGEST = 400  # numbers in a row of the column whose rows have different lengths, so that several threads read it
CORNERS = [(0, 0), (100, 200), (50, 270)]
FEW = torch.tensor([7, 2900, 1500])
SOME = ("and", ("cmp", "B", ">", 2990), ("cmp", "B", "<", 50000))


def unit(first, cards, data):
    """An HDU with a header and big-endian bytes."""
    cards = [("SIMPLE", "T") if first else ("XTENSION", "'BINTABLE'"), *cards]
    text = "".join(f"{key:8}= {value:>20}".ljust(80) for key, value in cards) + "END".ljust(80)
    padding = -len(text) % 2880
    return text.encode() + b" " * padding + data + bytes(-len(data) % 2880)


def swapped(numbers):
    """The bytes of each number in the other order."""
    size = numbers.element_size()
    return numbers.contiguous().view(torch.uint8).reshape(*numbers.shape, size).flip(-1)


def image_file(image):
    height, width = image.shape
    cards = [("BITPIX", -32), ("NAXIS", 2), ("NAXIS1", width), ("NAXIS2", height)]
    return unit(True, cards, bytes(swapped(image).flatten().tolist()))


def table_file(a, b):
    cards = [("BITPIX", 8), ("NAXIS", 2), ("NAXIS1", 12), ("NAXIS2", ROWS), ("PCOUNT", 0), ("GCOUNT", 1)]
    cards += [("TFIELDS", 2), ("TTYPE1", "'A'"), ("TFORM1", "'1J'"), ("TTYPE2", "'B'"), ("TFORM2", "'1D'")]
    rows = torch.cat([swapped(a), swapped(b)], dim=1)
    return unit(True, [("BITPIX", 8), ("NAXIS", 0)], b"") + unit(False, cards, bytes(rows.flatten().tolist()))


def ragged_file(values):
    """A table with one column. Its rows have 0, 1, ... and LONGEST - 1 numbers, again and again."""
    lengths = torch.arange(ROWS) % LONGEST
    places = torch.stack([lengths, (lengths.cumsum(0) - lengths) * 4], dim=1).to(torch.int32)
    heap = bytes(swapped(values).flatten().tolist())
    cards = [("BITPIX", 8), ("NAXIS", 2), ("NAXIS1", 8), ("NAXIS2", ROWS), ("PCOUNT", len(heap)), ("GCOUNT", 1)]
    cards += [("TFIELDS", 1), ("TTYPE1", "'C'"), ("TFORM1", f"'1PJ({LONGEST})'")]
    rows = bytes(swapped(places).flatten().tolist())
    return unit(True, [("BITPIX", 8), ("NAXIS", 0)], b"") + unit(False, cards, rows + heap)


def named_file(order, rows):
    """Some tables with names, in this order, and so many rows in each."""
    made = unit(True, [("BITPIX", 8), ("NAXIS", 0)], b"")
    for name in order:
        cards = [("BITPIX", 8), ("NAXIS", 2), ("NAXIS1", 4), ("NAXIS2", rows[name]), ("PCOUNT", 0), ("GCOUNT", 1)]
        cards += [("TFIELDS", 1), ("TTYPE1", f"'{name}'"), ("TFORM1", "'1J'"), ("EXTNAME", f"'{name}'")]
        made += unit(False, cards, bytes(4 * rows[name]))
    return made


def cut(image):
    return torch.stack([image[y : y + 30, x : x + 40] for x, y in CORNERS])


draw = torch.Generator().manual_seed(1)
IMAGES = [torch.rand(HEIGHT, WIDTH, generator=draw) for _ in range(2)]
TABLES = [
    {name: torch.arange(ROWS, dtype=dtype) + more for name, dtype in [("A", torch.int32), ("B", torch.float64)]}
    for more in (0, 100_000)
]
RAGGED = [torch.arange(int((torch.arange(ROWS) % LONGEST).sum()), dtype=torch.int32) + more for more in (0, 1 << 24)]
# How many rows the table DATA has. The other one has 7, and in each file it is at another place.
NAMED = [torch.tensor(3), torch.tensor(5)]
# Compressed, their tiles have other sizes, and all of them together have the same.
COUNTS = [torch.cat([torch.randn(HEIGHT // 2, WIDTH, generator=draw) * spread for spread in (3, 300)]).to(torch.int16)]
COUNTS.append(COUNTS[0].flip(0))
FILES = {
    "image": lambda path, number: path.write_bytes(image_file(IMAGES[number])),
    "counts": lambda path, number: _native.write_file(
        str(path), [{"data": COUNTS[number], "header": {}}], algorithm="RICE_1"
    ),
    "table": lambda path, number: path.write_bytes(table_file(*TABLES[number].values())),
    "ragged": lambda path, number: path.write_bytes(ragged_file(RAGGED[number])),
    "names": lambda path, number: path.write_bytes(
        named_file(["DATA", "OTHER"] if number else ["OTHER", "DATA"], {"DATA": int(NAMED[number]), "OTHER": 7})
    ),
}
SAME_CORNERS = [(y, x) for x, y in CORNERS]  # as the core takes them
# What is in the file, what opens it or takes its name, what reads, and what comes out of each version.
KEPT = {
    "an image": ("image", _native.FitsFile, lambda file: file.read_image(0), IMAGES),
    "cutouts": (
        "image",
        lambda path: _native.ImageReader(path, 0),
        lambda image: image.read_cutouts(CORNERS, 40, 30),
        [cut(image) for image in IMAGES],
    ),
    "an image of the core": ("image", torchfits.open_image, lambda image: image.read(), IMAGES),
    "cutouts of the core": (
        "image",
        torchfits.open_image,
        lambda image: image.cutouts(SAME_CORNERS, 30, 40),
        [cut(image) for image in IMAGES],
    ),
    "a compressed image of the core": ("counts", torchfits.open_image, lambda image: image.read(), COUNTS),
    "compressed cutouts of the core": (
        "counts",
        torchfits.open_image,
        lambda image: image.cutouts(SAME_CORNERS, 30, 40),
        [cut(image).float() for image in COUNTS],
    ),
    "a table": ("table", lambda path: _native.Table(path, 1), lambda table: table.read(), TABLES),
    "some rows": (
        "table",
        lambda path: _native.Table(path, 1),
        lambda table: table.read(rows=FEW),
        [{name: column[FEW] for name, column in table.items()} for table in TABLES],
    ),
    "rows where": (
        "table",
        lambda path: _native.Table(path, 1),
        lambda table: table.read(["A"], where=SOME),
        [{"A": table["A"][(table["B"] > 2990) & (table["B"] < 50000)]} for table in TABLES],
    ),
    "rows of different lengths": (
        "ragged",
        lambda path: _native.Table(path, 1),
        lambda table: table.read()["C"][0],
        RAGGED,
    ),
}
BY_NAME = {
    "an image": ("image", lambda path: _native.read_image(path, 0), IMAGES),
    "an image of the core": ("image", lambda path: torchfits.open_image(path).read(), IMAGES),
    "a compressed image": ("counts", lambda path: _native.read_image(path, 1), COUNTS),
    "a compressed image of the core": ("counts", lambda path: torchfits.open_image(path).read(), COUNTS),
    "a stack": ("image", lambda path: _native.read_stack([path], 0), [image[None] for image in IMAGES]),
    "cutouts": (
        "image",
        lambda path: _native.read_cutouts(path, 0, CORNERS, 40, 30),
        [cut(image) for image in IMAGES],
    ),
    "a table": ("table", lambda path: _native.Table(path, 1).read(), TABLES),
    "rows of different lengths": ("ragged", lambda path: _native.Table(path, 1).read()["C"][0], RAGGED),
    "rows of a name": ("names", lambda path: torch.tensor(_native.read_nrows(path, "DATA")), NAMED),
    "columns of a name": (
        "names",
        lambda path: torch.tensor(_native.read_colnames(path, "DATA") == ["DATA"]),
        [torch.tensor(True)] * 2,
    ),
    "how many": ("image", lambda path: torch.tensor(_native.read_num_hdus(path)), [torch.tensor(1)] * 2),
}


def is_same(made, wanted):
    if isinstance(wanted, dict):
        return made.keys() == wanted.keys() and all(torch.equal(made[name], wanted[name]) for name in wanted)
    return torch.equal(made, wanted)


def read_while_it_changes(folder, how, kind, start, read, wanted):
    """Read many times while a program writes all the time."""
    versions = [folder / f"version{number}.fits" for number in range(2)]
    for number, version in enumerate(versions):
        FILES[kind](version, number)
    path = folder / "file.fits"
    path.write_bytes(versions[0].read_bytes())
    file = start(str(path))
    right, wrong = 0, 0
    with subprocess.Popen([sys.executable, "-I", "-c", WRITER, path, how, *versions], stdout=subprocess.PIPE) as writer:
        try:
            assert writer.stdout.readline() == b"go\n"
            begin = time.monotonic()
            while (spent := time.monotonic() - begin) < 0.3 or (right == 0 and spent < 10):
                try:
                    made = read(file)
                except (OSError, RuntimeError):
                    continue
                if made is None:
                    continue  # They cannot be read together, and whoever wants them reads them one by one.
                is_right = any(is_same(made, version) for version in wanted)
                right, wrong = right + is_right, wrong + (not is_right)
            assert writer.poll() is None
        finally:
            writer.kill()
    assert (right > 0, wrong) == (True, 0)


# Only Linux tells that a program is in the middle of a write. Elsewhere, a read can have some of both versions.
over = pytest.param("over", marks=pytest.mark.skipif(sys.platform != "linux", reason="only Linux tells"))


@pytest.mark.parametrize("how", ["cut", over])
@pytest.mark.parametrize("what", KEPT)
def test_an_open_file_gives_one_of_the_versions(what, how, tmp_path):
    read_while_it_changes(tmp_path, how, *KEPT[what])


@pytest.mark.parametrize("how", ["cut", over, "name"])
@pytest.mark.parametrize("what", BY_NAME)
def test_a_file_by_name_gives_one_of_the_versions(what, how, tmp_path):
    kind, read, wanted = BY_NAME[what]
    read_while_it_changes(tmp_path, how, kind, str, read, wanted)


@pytest.mark.parametrize("what", KEPT)
def test_every_change_is_seen_at_once(what, tmp_path):
    """Some systems count the time of a file in steps, and give it the same one after two quick changes."""
    kind, start, read, wanted = KEPT[what]
    path, contents = tmp_path / "file.fits", []
    for number in range(2):
        version = tmp_path / f"version{number}.fits"
        FILES[kind](version, number)
        contents.append(version.read_bytes())
    with open(path, "wb", 0) as file:

        def write(number):
            file.seek(0)
            file.write(contents[number])
            file.truncate()

        for _ in range(30):
            write(0)
            kept = start(str(path))
            for number in (0, 1, 0, 1):
                write(number)
                assert is_same(read(kept), wanted[number])


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux tells")
@pytest.mark.parametrize("stays_open", [False, True])
def test_a_long_write_is_seen_as_a_whole(stays_open, tmp_path):
    """One call can write a whole image, and that takes some milliseconds. Whoever reads its first and its last rows
    twice in this time could take the same wrong numbers for right."""
    height, width = 4000, 2000
    cards = [("BITPIX", -32), ("NAXIS", 2), ("NAXIS1", width), ("NAXIS2", height)]
    versions = [tmp_path / f"version{number}.fits" for number in range(2)]
    for number, version in enumerate(versions):
        version.write_bytes(unit(True, cards, struct.pack(">f", number) * (height * width)))
    path = tmp_path / "file.fits"
    path.write_bytes(versions[0].read_bytes())
    corners = [(5, 0), (9, height - 8)]
    image = _native.ImageReader(str(path), 0) if stays_open else None
    answers = set()
    with subprocess.Popen(
        [sys.executable, "-I", "-c", WRITER, path, "over", *versions], stdout=subprocess.PIPE
    ) as writer:
        try:
            assert writer.stdout.readline() == b"go\n"
            begin = time.monotonic()
            while (spent := time.monotonic() - begin) < 0.7 or (len(answers) < 2 and spent < 20):
                try:
                    cut = image.read_cutouts if image else partial(_native.read_cutouts, str(path), 0)
                    made = cut(corners, 8, 8)
                except (OSError, RuntimeError):
                    continue  # Some systems give no moment without a change.
                answers.add(tuple(made.flatten().unique().tolist()))
        finally:
            writer.kill()
    assert answers == {(0.0,), (1.0,)}


def mark(file, is_new):
    """Say that a file changes from now on, or that it is whole, as torchfits does: with a lock on a byte that no file
    has."""
    kind = fcntl.F_WRLCK if is_new else fcntl.F_UNLCK
    # This is F_OFD_SETLK in Linux, which not every Python has.
    fcntl.fcntl(file, 37, struct.pack("hhqqi", kind, os.SEEK_SET, 2**63 - 2, 1, 0))


@needs_marks
@pytest.mark.parametrize("what", BY_NAME)
def test_nobody_reads_in_the_middle_of_a_change(what, tmp_path):
    kind, read, wanted = BY_NAME[what]
    versions = [tmp_path / f"version{number}.fits" for number in range(2)]
    for number, version in enumerate(versions):
        FILES[kind](version, number)
    path, new = tmp_path / "file.fits", versions[1].read_bytes()
    path.write_bytes(versions[0].read_bytes())
    with open(path, "r+b", 0) as file, ThreadPoolExecutor(1) as pool:
        mark(file, True)
        file.write(new[: len(new) // 2])
        reading = pool.submit(read, str(path))
        with pytest.raises(TimeoutError):
            reading.result(0.05)
        file.write(new[len(new) // 2 :])
        file.truncate()
        mark(file, False)
        made = reading.result(10)
        # Files that have just changed are not read together, but one by one.
        assert is_same(made, wanted[1]) or (made is None and what == "a stack")


@needs_marks
def test_a_change_that_takes_too_long(tmp_path):
    path = tmp_path / "file.fits"
    path.write_bytes(image_file(IMAGES[0]))
    calls = [torchfits.open_image, torchfits.image.info, lambda path: _native.read_image(path, 0)]
    with open(path, "r+b", 0) as file, ThreadPoolExecutor(3) as pool:
        mark(file, True)
        for reading in [pool.submit(call, str(path)) for call in calls]:
            with pytest.raises((OSError, RuntimeError), match=r"file.fits.* in the middle of a change to this file"):
                reading.result(20)
        mark(file, False)
        assert is_same(torchfits.open_image(path).read(), IMAGES[0])


# Make one new file after the other, each with its name from the beginning.
MAKER = """
import sys, time
import numpy as np
from torchfits import _native
print("go", flush=True)
for number in range(int(sys.argv[2])):
    pixels = np.full((300, 200), number, "f4")
    hdus = [{"data": pixels, "header": {}}, {"_raw_data": {"a": pixels[:, 0], "b": pixels}, "header": {}}]
    _native.write_file(sys.argv[1] % number, hdus)
    time.sleep(0.0005)
"""


@needs_marks
def test_nobody_reads_a_part_of_a_new_file(tmp_path):
    path, count = str(tmp_path / "file%d.fits"), 200
    environment = os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)}
    program = [sys.executable, "-c", MAKER, path, str(count)]
    with subprocess.Popen(program, stdout=subprocess.PIPE, env=environment) as maker:
        assert maker.stdout.readline() == b"go\n"
        for number in range(count):
            while not os.path.exists(path % number):
                assert maker.poll() is None
            rows = _native.Table(path % number, 1).read()
            read = [_native.read_image(path % number, 0), rows["a"], rows["b"]]
            assert [part.unique().tolist() for part in read] == [[number]] * 3


def test_a_file_that_stays_cut_off_is_an_error(tmp_path):
    path = tmp_path / "file.fits"
    path.write_bytes(image_file(IMAGES[0]))
    time.sleep(0.1)
    reader = _native.ImageReader(str(path), 0)
    assert is_same(reader.read_cutouts(CORNERS, 40, 30), cut(IMAGES[0]))
    with path.open("r+b") as file:
        file.truncate(100_000)
    begin = time.monotonic()
    for read in [lambda: reader.read_cutouts(CORNERS, 40, 30), lambda: _native.read_image(str(path), 0)]:
        with pytest.raises((OSError, RuntimeError)):
            read()
    # Nobody waits for a file that does not change any more.
    assert time.monotonic() - begin < 1


def test_an_open_image_has_the_size_that_it_has_now(tmp_path):
    path = tmp_path / "file.fits"
    path.write_bytes(image_file(IMAGES[0]))
    reader = _native.ImageReader(str(path), 0)
    version = reader.version()
    assert (reader.height, reader.width) == (HEIGHT, WIDTH)
    assert reader.version() == version == _native.FitsFile(str(path)).version()
    other = IMAGES[1][:100, :150]
    with path.open("r+b") as file:
        file.write(image_file(other))
        file.truncate()
    assert (reader.height, reader.width) == (100, 150)
    assert reader.version() != version
    assert torch.equal(reader.read(0, 0, 150, 100), other)
    reader.close()
    assert (reader.height, reader.width) == (HEIGHT, WIDTH)
    with pytest.raises(RuntimeError, match="closed"):
        reader.version()


def test_an_open_table_is_the_one_that_has_its_name_now(tmp_path):
    path = tmp_path / "file.fits"

    def write(content):
        with path.open("r+b" if path.exists() else "wb") as file:
            file.write(content)
            file.truncate()

    write(named_file(["DATA", "OTHER"], {"DATA": 5, "OTHER": 6}))
    by_name, by_number = (_native.Table(str(path), hdu) for hdu in ("DATA", 1))
    write(named_file(["OTHER", "DATA"], {"DATA": 7, "OTHER": 8}))
    assert (by_name.num_rows, by_name.columns, len(by_name.read()["DATA"])) == (7, ["DATA"], 7)
    assert "'DATA'" in by_name.header_text()
    assert (by_number.num_rows, by_number.columns) == (8, ["OTHER"])
    # Without a table there, everybody can still learn that the file is another one.
    versions = [by_name.version, by_number.version]
    write(image_file(IMAGES[0]))
    for table, version in zip((by_name, by_number), versions):
        assert table.version == _native.FitsFile(str(path)).version() != version
        with pytest.raises(RuntimeError):
            table.read()


def test_an_open_image_is_the_one_that_has_its_name_now(tmp_path):
    path = tmp_path / "file.fits"

    def write(names):
        shape = [("BITPIX", -32), ("NAXIS", 2), ("NAXIS1", 3), ("NAXIS2", 2)]
        made = unit(True, [("BITPIX", 8), ("NAXIS", 0)], b"")
        for name in names:
            values = swapped(torch.full((6, 1), float(ord(name))))
            made += unit(False, [*shape, ("EXTNAME", f"'{name}'")], bytes(values.flatten().tolist()))
        path.write_bytes(made.replace(b"'BINTABLE'", b"'IMAGE   '"))

    write("AB")
    by_name, by_number = (_native.ImageReader(str(path), hdu) for hdu in ("A", 1))
    for names in ("AB", "BA", "CBA"):
        write(names)
        assert by_name.read(0, 0, 3, 2).unique().tolist() == [ord("A")]
        assert by_number.read(0, 0, 3, 2).unique().tolist() == [ord(names[0])]
    write("BC")
    with pytest.raises(RuntimeError):
        by_name.read(0, 0, 3, 2)
