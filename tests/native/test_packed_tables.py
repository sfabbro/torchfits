"""Tables that are compressed in tiles of rows. What `_native` makes of a table is unpacked again by a slow reader that
is written here, by CFITSIO, and by `_native`, and each has to find the bytes of the table that was there before."""

import ctypes
import gzip
import itertools
import os
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from astropy.io import fits

from test_tables import NUMBERS, any_cards, any_cells, any_choice, block, cut, run_alone, same, table
from torchfits import _native

ROOT = Path(__file__).resolve().parents[2]
# How many random tables there are.
TABLES = int(os.environ.get("TORCHFITS_PACKED_TABLES", 60))
# For integers of so many bytes, RICE_1 has these: the bits that say how a block is packed, and the number that says
# that it is not.
RICE = {1: (3, 7), 2: (4, 15), 4: (5, 26)}


# ---- a slow reader ----


def unrice(data, count, size):
    """The numbers that RICE_1 has packed, 32 at a time, as their bytes."""
    bits = iter(bin(int.from_bytes(b"\1" + data))[3:])

    def take(count):
        return int("".join(next(bits) for _ in range(count)) or "0", 2)

    kind, plain = RICE[size]
    last, numbers = take(8 * size), []
    while len(numbers) < count:
        way = take(kind)
        for _ in range(min(32, count - len(numbers))):
            if way == 0:
                step = 0
            elif way == plain:
                step = take(8 * size)
            else:
                high = 0
                while next(bits) == "0":
                    high += 1
                step = high << way - 1 | take(way - 1)
            last = (last + (~(step >> 1) if step & 1 else step >> 1)) % (1 << 8 * size)
            numbers.append(last)
    return np.array(numbers, f">u{size}").tobytes()


def unpack(data, codec, size, unit):
    """The `size` bytes of numbers with `unit` bytes each. Like CFITSIO, this does not shuffle those with 16."""
    if codec == "RICE_1":
        return unrice(data, size // unit, unit)
    plain = gzip.decompress(data)
    return np.frombuffer(plain, "u1").reshape(unit, -1).T.tobytes() if codec == "GZIP_2" and unit < 16 else plain


def data_of(path):
    """The data unit of the table that was compressed, with 0 where it had nothing. This is only for tables whose arrays
    have places of 16 bytes."""
    with fits.open(path, disable_image_compression=True) as file:
        header, start = file[1].header, file[1].fileinfo()["datLoc"]
    stored = path.read_bytes()[start:]
    row, rows, tile = header["ZNAXIS1"], header["ZNAXIS2"], header["ZTILELEN"]
    table = np.zeros((rows, row), "u1")
    heap = bytearray(header["ZPCOUNT"])
    packed = stored[header["NAXIS1"] * header["NAXIS2"] :]
    assert len(block(stored[: header["NAXIS1"] * header["NAXIS2"] + header["PCOUNT"]])) == len(stored)
    at = 0
    for number in range(1, header["TFIELDS"] + 1):
        form, codec = header[f"ZFORM{number}"], header[f"ZCTYP{number}"]
        longest = 0
        repeat, letter = int(form[: -len(form.lstrip("0123456789"))] or 1), form.lstrip("0123456789")
        is_array = letter[0] == "Q"
        kind = np.dtype(NUMBERS.get(letter[is_array], "u1"))
        width = 16 if is_array else (repeat + 7) // 8 if letter == "X" else repeat * kind.itemsize
        for index, first in enumerate(range(0, rows, tile)):
            count = min(tile, rows - first)
            place = header["NAXIS1"] * index + 16 * (number - 1)
            size, begin = np.frombuffer(stored, ">i8", 2, place).tolist()
            longest = max(longest, size)
            cells = packed[begin : begin + size]
            if not is_array:
                cells = unpack(cells, codec, count * width, kind.itemsize) if width else b""
                table[first : first + count, at : at + width] = np.frombuffer(cells, "u1").reshape(count, width)
                continue
            cells = np.frombuffer(gzip.decompress(cells), "u1")
            old, new = np.split(cells, [16 * count])
            table[first : first + count, at : at + 16] = old.reshape(count, 16)
            for (length, begin), (size, there) in zip(*(x.view(">i8").reshape(-1, 2).tolist() for x in (old, new))):
                array, full = packed[there : there + size], length * kind.itemsize
                heap[begin : begin + full] = array if size == full else unpack(array, codec, full, kind.itemsize)
        at += width
        assert header[f"TFORM{number}"] == f"1QB({longest})"
    return table.tobytes() + heap


@pytest.fixture(scope="session")
def funpack():
    """What `funpack` does: a function that takes a file with a compressed table, and writes one with it as it was.
    Without the source of CFITSIO, it is None."""
    if "CFITSIO_TREE" not in os.environ:
        return None
    sys.path.append(str(ROOT / "rust" / "compat" / "tests"))
    import reference

    library = ctypes.CDLL(str(reference.build()))

    def work(path, out):
        old, new, status = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_int()
        library.ffdkopn(ctypes.byref(old), bytes(path), 0, ctypes.byref(status))
        library.ffdkinit(ctypes.byref(new), bytes(out), ctypes.byref(status))
        library.ffcopy(old, new, 0, ctypes.byref(status))
        library.ffmahd(old, 2, None, ctypes.byref(status))
        library.fits_uncompress_table(old, new, ctypes.byref(status))
        library.ffclos(new, ctypes.byref(status))
        library.ffclos(old, ctypes.byref(status))
        assert status.value == 0

    return work


# ---- compressed files ----


def pack(path, out, codecs, rows):
    """Write a file with the table of another one, compressed in tiles of so many rows."""
    (_, _, end, _), (_, _, _, header) = _native.read_places(str(path))
    plain = fits.Header.fromstring(header)

    def packed(tiles, rows, heap, longest, codecs):
        new = plain.copy()
        new.update(NAXIS1=16 * len(codecs), NAXIS2=tiles, PCOUNT=heap, ZTABLE=True, ZTILELEN=rows)
        new.update({f"Z{name}": plain[name] for name in ("NAXIS1", "NAXIS2", "PCOUNT")})
        for number, (size, codec) in enumerate(zip(longest, codecs), 1):
            new.update({f"TFORM{number}": f"1QB({size})", f"ZFORM{number}": plain[f"TFORM{number}"]})
            new[f"ZCTYP{number}"] = codec
        return new.tostring().encode()

    count = plain["TFIELDS"]
    start = path.read_bytes()[:end]
    size = len(packed(0, 0, 0, [0] * count, [""] * count))
    out.write_bytes(start + bytes(size))
    made = _native.pack_table(str(path), 1, str(out), end + size, codecs, rows)
    tiles, rows, heap, _, codecs = made
    data = out.read_bytes()[end + size :]
    assert len(data) == 16 * tiles * count + heap
    out.write_bytes(start + packed(*made) + block(data))


def smooth(random, stored, values):
    """The same cells, or rows of them that say little new, so that a codec gains something."""
    if random.random() < 0.3:
        return stored, values
    rows = np.sort(random.integers(0, max(1, len(stored) // 8), len(stored)))
    return stored[rows], values[rows]


def any_table(random, path, any_cards=any_cards):
    """A table with columns and arrays of any kind, and codecs that go with them."""
    count = int(random.choice([1, 2, 5, 40, 300, 3000]))
    columns, cells, codecs, heap = [], [], [], bytearray()
    for i in range(random.integers(1, 6)):
        letter = str(random.choice(list("LXBAIJKEDCM")))
        is_array = letter != "X" and random.random() < 0.4
        if is_array:
            places = []
            for _ in range(count):
                # Some rows have the same array, or none, and some programs leave gaps.
                if places and random.random() < 0.1:
                    places.append(places[random.integers(0, len(places))])
                    continue
                size = int(random.choice([0, 1, 3, 8, 40, 200 if count < 3000 else 10]))
                array = smooth(random, *any_cells(random, letter, size + 1, 1))[0][:size]
                heap += bytes(random.choice([0, 0, 0, 7]))
                places.append((size, len(heap)))
                heap += array.tobytes()
            stored = np.array(places, ">i8").view("u1").reshape(count, 16)
            form = f"1Q{letter}({max(size for size, _ in places)})"
        else:
            repeat = int(random.choice([0, 1, 1, 1, 2, 5, 17]))
            stored, _ = smooth(random, *any_cells(random, letter, count, repeat))
            form = f"{repeat}{letter}"
        columns.append((f"C{i}", form, any_cards(random, letter)))
        cells.append(stored)
        codecs.append(str(random.choice(["GZIP_1", "GZIP_2"] + ["RICE_1"] * 3 * (letter in "BIJ"))))
    if not any(cell.size for cell in cells):
        columns, cells, codecs = [("C", "1L", {})], [np.full((count, 1), ord("T"), "u1")], ["GZIP_2"]
    return table(path, columns, cut(np.concatenate(cells, axis=1)), bytes(heap)), codecs


def data_unit(path):
    """The bytes of the table in the first extension, without the zeros behind them."""
    with fits.open(path) as file:
        header, start = file[1].header, file[1].fileinfo()["datLoc"]
    return path.read_bytes()[start:][: header["NAXIS1"] * header["NAXIS2"] + header["PCOUNT"]]


def is_same(one, other):
    """Whether two columns have the same values, or arrays."""
    return all(map(same, one, other)) if isinstance(one, tuple) else same(one, other)


def test_random_tables(tmp_path, funpack):
    path, out, again = (tmp_path / name for name in ("a.fits", "packed.fits", "again.fits"))
    for seed in range(TABLES):
        random = np.random.default_rng(seed)
        plain, codecs = any_table(random, path)
        rows = int(random.choice([1, 7, 100, 10**9] if plain.num_rows < 3000 else [500, 10**9]))
        why = f"TORCHFITS_PACKED_TABLES={seed + 1}: the table {seed}, {codecs}, tiles of {rows} rows"
        pack(path, out, codecs, rows)
        data = data_unit(path)
        assert data_of(out) == data, why
        # `_native` makes the same file as before, and `funpack` the same table.
        again.write_bytes(path.read_bytes()[:2880])
        end = _native.unpack_table(str(out), 1, str(again), 2880)
        assert end == again.stat().st_size and again.read_bytes() == path.read_bytes(), why
        # Whoever only reads it need not know that it was compressed.
        tables = [_native.Table(str(out))]
        # CFITSIO writes to memory that is not its own if a table has texts of variable length.
        if funpack and not any(form.startswith("1QA") for form in fits.getheader(path, 1)["TFORM*"].values()):
            again.unlink()
            funpack(out, again)
            tables.append(_native.Table(str(again)))
        for how, _ in any_choice(random, plain.num_rows):
            expected = plain.read(**how)
            for index, found in enumerate(made.read(**how) for made in tables):
                assert all(map(is_same, expected.values(), found.values())), (why, how, ["_native", "CFITSIO"][index])


# ---- what cannot be compressed, and damaged tables ----


NUMBERS_OF_CARDS = [0, 1, 2, -1, 0.5, 1.0, 1e-3, -128, 32768, 2**31, 2**63, 1e300, True, "2", "", "junk"]
# Cards that make no sense, or that nobody expects on a column of this type.
ODD = {
    "TSCAL": NUMBERS_OF_CARDS,
    "TZERO": NUMBERS_OF_CARDS,
    "TNULL": [0, 1, -1, 255, 300, -128, -32768, 1.0, 10**20, True, "1", "", "junk"],
    "TDIM": ["(1,2)", "(3)", "(2,2)", "(0)", "junk", 2],
}


def odd_cards(random, _):
    return {key: values[random.integers(0, len(values))] for key, values in ODD.items() if random.random() < 0.3}


def rows_of(column):
    """The value of each row, or its array."""
    if not isinstance(column, tuple):
        return list(np.asarray(column))
    values, ends = map(np.asarray, column)
    return [values[start:end] for start, end in itertools.pairwise(ends)]


def test_every_way_to_an_odd_column_gives_the_same(tmp_path):
    path, out = tmp_path / "a.fits", tmp_path / "packed.fits"
    read = refused = 0
    for seed in range(TABLES):
        random = np.random.default_rng(seed)
        plain, codecs = any_table(random, path, odd_cards)
        pack(path, out, codecs, int(random.choice([7, 500])))
        tables = plain, _native.Table(str(out))
        for name in plain.columns:
            wishes = {"nulls": random.random() < 0.7, "strip": random.random() < 0.5}
            try:
                whole = rows_of(plain.read([name], **wishes)[name])
            except (RuntimeError, ValueError) as error:
                with pytest.raises(type(error), match=re.escape(str(error))):
                    tables[1].read([name], **wishes)
                refused += 1
                continue
            read += 1
            is_missing = "isnull", name
            choices = [({"where": ("or", (*is_missing, True), (*is_missing, False))}, slice(None))]
            is_complex = whole[0].dtype.kind == "c"
            choices = [] if is_complex or np.ndim(whole[0]) else choices
            everything = None if is_complex else pa.record_batch(plain.read_arrow([name], **wishes)).column(0)
            for (how, chosen), made in itertools.product(choices + any_choice(random, len(whole)), tables):
                found, expected = rows_of(made.read([name], **wishes, **how)[name]), np.arange(len(whole))[chosen]
                assert len(found) == len(expected), (seed, name, how)
                assert all(same(one, whole[row]) for one, row in zip(found, expected)), (seed, name, how)
                if is_complex:
                    continue
                arrow = pa.record_batch(made.read_arrow([name], **wishes, **how)).column(0)
                assert repr(arrow.to_pylist()) == repr(everything.take(pa.array(expected)).to_pylist()), (
                    seed,
                    name,
                    how,
                )
    assert read > 2 * TABLES and refused > 0, (read, refused)


def test_what_cannot_be_packed(tmp_path):
    """The error says why, and the file that was to get the table has its old bytes and no others."""
    path, out = tmp_path / "a.fits", tmp_path / "b.fits"
    old = b"old" * 1000
    one, row = [("A", "1J", {})], [bytes(4)]
    cases = [
        ((one, row), [], 1, "one codec per column is required"),
        ((one, row), ["GZIP_1"] * 2, 1, "one codec per column is required"),
        ((one, row), ["GZIP_1"], 0, "tile_rows must be positive"),
        ((one, row), ["PLIO_1"], 1, 'column A: unsupported column compression "PLIO_1"'),
        ((one, []), ["GZIP_1"], 1, "an empty table is not tile-compressed"),
        (([], [b""]), [], 1, "an empty table is not tile-compressed"),
        (([("A", "PX(9)", {})], [bytes(8)]), ["GZIP_1"], 1, "column A: variable-length bit columns cannot be"),
    ]
    for letter in "LXAKEDCM":
        columns = [("I", "1J", {}), (letter, f"1{letter}", {})]
        rows = [bytes(4 + np.dtype(NUMBERS.get(letter, "u1")).itemsize)]
        text = f"column {letter}: RICE_1 is only for integers of 8, 16 and 32 bits"
        cases.append(((columns, rows), ["RICE_1"] * 2, 1, text))
    for (columns, rows), codecs, size, text in cases:
        table(path, columns, rows, row_bytes=None if rows else 4)
        out.write_bytes(old)
        with pytest.raises(ValueError, match=re.escape(text)):
            _native.pack_table(str(path), 1, str(out), 5000, codecs, size)
        assert out.read_bytes() == old

    texts = tmp_path / "text.fits"
    table(texts, [("A", "I4", {"TBCOL": 1})], [b"   7"], kind="TABLE")
    table(path, one, row)
    pack(path, tmp_path / "packed.fits", ["GZIP_1"], 1)
    for path in (texts, tmp_path / "packed.fits"):
        with pytest.raises(ValueError, match="only binary tables can be tile-compressed"):
            _native.pack_table(str(path), 1, str(out), 5000, ["GZIP_1"], 1)
    for path in (texts, tmp_path / "a.fits"):
        with pytest.raises(ValueError, match="not a tile-compressed table"):
            _native.unpack_table(str(path), 1, str(out), len(old))
    assert out.read_bytes() == old


def places(kind, *pairs):
    """What the rows say about an array each: its length, and its place in the heap."""
    return [np.array(pair, kind).tobytes() for pair in pairs]


def test_the_place_of_an_array_without_values(tmp_path):
    """Some programs leave anything there. It is there again after the table is unpacked."""
    path, out, again = (tmp_path / name for name in ("a.fits", "packed.fits", "again.fits"))
    odd = {"P": (">i4", [10**9, -5, 2**31 - 1]), "Q": (">i8", [10**17, -5, 2**63 - 1, -(2**63)])}
    for letter, (kind, starts) in odd.items():
        for pairs in itertools.permutations([(2, 0), (1, 8), *((0, start) for start in starts)]):
            plain = table(path, [("A", f"{letter}J(2)", {})], places(kind, *pairs), bytes(range(12)))
            assert np.diff(plain.read()["A"][1]).tolist() == [count for count, _ in pairs]
            pack(path, out, ["GZIP_2"], 4)
            assert is_same(_native.Table(str(out)).read()["A"], plain.read()["A"])
            again.write_bytes(path.read_bytes()[:2880])
            _native.unpack_table(str(out), 1, str(again), 2880)
            assert again.read_bytes() == path.read_bytes()


def test_only_numbers_with_several_bytes_are_shuffled(tmp_path):
    """There is nothing to shuffle in single bytes, and the header says so. The others are what the caller has asked for."""
    path, out = tmp_path / "a.fits", tmp_path / "packed.fits"
    forms = {"1L": "?", "3B": "u1", "9X": "X", "5A": "S5", "2I": ">i2", "J": ">i4", "K": ">i8", "E": ">f4", "2D": ">f8"}
    made = {form: np.zeros((50, 9), "?") if form == "9X" else np.zeros(50, kind) for form, kind in forms.items()}
    made |= {form: np.zeros((50, int(form[0])), forms[form]) for form in ("3B", "2I", "2D")}
    fits.BinTableHDU.from_columns([fits.Column(form, form, array=made[form]) for form in forms]).writeto(path)
    codecs = {}
    for codec in "GZIP_1", "GZIP_2":
        pack(path, out, [codec] * len(forms), 20)
        with fits.open(out, disable_image_compression=True) as file:
            codecs[codec] = [file[1].header[f"ZCTYP{i + 1}"] for i in range(len(forms))]
    assert codecs == {"GZIP_1": ["GZIP_1"] * 9, "GZIP_2": ["GZIP_1"] * 4 + ["GZIP_2"] * 5}


def test_arrays_that_are_not_in_the_heap(tmp_path):
    path, out = tmp_path / "a.fits", tmp_path / "b.fits"
    out.write_bytes(b"old")
    wrong = [(3, 0), (1, 8), (2, 4), (-1, 0), (1, -4), (2**62, 0), (1, 2**63 - 1), (2**63 - 1, 2**63 - 1)]
    for pair in wrong:
        rows = places(">i8", *[(2, 0)] * 6, pair)
        table(path, [("A", "QJ(3)", {})], rows, bytes(8))
        with pytest.raises(RuntimeError, match="column A row 7: its array is not in a heap with 8 bytes"):
            _native.pack_table(str(path), 1, str(out), 3, ["GZIP_1"], 2)
        assert out.read_bytes() == b"old"


def test_a_small_table_does_not_become_a_large_one(tmp_path):
    """Its rows can have no bytes, or all of them the same array."""
    lines = """
import os
for path in sys.argv[1:]:
    print(outcome(lambda: _native.pack_table(path, 1, path + ".out", 0, ["GZIP_1"], 1)), os.path.getsize(path + ".out"))
print(most() >> 30, "GB")
"""
    table(tmp_path / "0", [("A", "0J", {})], [b""], count=10**8)
    table(tmp_path / "1", [("A", "0J", {})], [b""], count=2**62)
    size = 1 << 20
    table(tmp_path / "2", [("A", "PB", {})], places(">i4", (size, 0)) * 10**5, bytes(size))
    for name in "012":
        (tmp_path / f"{name}.out").touch()
    assert run_alone(lines, *(tmp_path / name for name in "012")) == ["RuntimeError 0"] * 3 + ["0 GB"]
