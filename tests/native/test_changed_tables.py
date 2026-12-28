"""Rows and columns of tables after any changes, next to a model in memory. Astropy and CFITSIO read the same."""

import os
from pathlib import Path

import fitsio
import numpy as np
import pytest
from astropy.io import fits

import torchfits
from torchfits import _native

# How many random tables there are of each kind.
TABLES = int(os.environ.get("TORCHFITS_CHANGED_TABLES", 12))
# The letters of TFORM with their numbers. An A is a text, and a P stands before the letter of an array of any length.
NUMBERS = {"B": "u1", "I": "i2", "J": "i4", "K": "i8", "E": "f4", "D": "f8", "C": "c8", "M": "c16", "L": "?"}
BINARY = [*NUMBERS, "3I", "5E", "2L", "7B", "8A", "PI", "PD", "PB", "PC"]
# The columns of a table whose numbers are texts, with the number that each has to hold.
ASCII = {"I6": "i2", "I11": "i4", "E16.8": "f4", "E24.16": "f8", "A8": "A"}


def numbers(draw, dtype, shape):
    dtype = np.dtype(dtype)
    if dtype.kind == "b":
        return draw.integers(0, 2, shape).astype(bool)
    if dtype.kind == "f":
        return draw.normal(size=shape).astype(dtype)
    if dtype.kind == "c":
        return (draw.normal(size=shape) + 1j * draw.normal(size=shape)).astype(dtype)
    return draw.integers(np.iinfo(dtype).min, np.iinfo(dtype).max, shape, dtype, endpoint=True)


def values(draw, form, count):
    """So many rows of a column, as a list with one entry for each."""
    if form in ASCII and form != "A8":
        return list(numbers(draw, ASCII[form], count))
    if form in ("8A", "A8"):
        return ["".join(draw.choice(list("ab c'"), draw.integers(0, 9))).rstrip() for _ in range(count)]
    if form[0] == "P":
        return [numbers(draw, NUMBERS[form[1]], draw.integers(0, 6)) for _ in range(count)]
    repeat = int(form[:-1] or 1)
    return list(numbers(draw, NUMBERS[form[-1]], count if repeat == 1 else (count, repeat)))


class Table:
    """What a table should have: the form of each column, and its rows as a list."""

    def __init__(self, path, forms, draw, count):
        self.path, self.forms, self.draw = str(path), forms, draw
        self.rows = self.new(count)
        self.count = count

    def new(self, count, names=None):
        """Other rows for these columns, or for all of them."""
        return {name: values(self.draw, self.forms[name], count) for name in names or self.forms}

    def for_writing(self, rows):
        """Rows as `_native` takes them."""
        lists = [name for name, form in self.forms.items() if form in ("8A", "A8") or form[0] == "P"]
        dtype = {name: NUMBERS.get(form[-1]) or ASCII.get(form) for name, form in self.forms.items()}
        return {name: rows[name] if name in lists else np.array(rows[name], dtype[name]) for name in rows}

    def replace(self, first, count, rows, names=None):
        """Put rows in the place of so many others."""
        for name in names or self.forms:
            self.rows[name][first : first + count] = rows[name]
        self.count = len(next(iter(self.rows.values())))

    def most_heap(self):
        """If the arrays need more bytes than this, their places need 16 bytes each, and all rows get longer."""
        return {"most_heap": int(self.draw.choice([0, 3000, 1 << 31], p=[0.1, 0.3, 0.6]))}

    # Each of these changes the file and what it should have.

    def append(self):
        rows = self.new(int(self.draw.integers(1, 90)))
        assert _native.append_rows(self.path, 1, self.for_writing(rows), **self.most_heap())
        self.replace(self.count, 0, rows)

    def stream(self):
        """Rows that come in several batches."""
        stream = _native.TableStream(self.path, 1)
        for _ in range(int(self.draw.integers(0, 4))):
            rows = self.new(int(self.draw.integers(1, 40)))
            stream.write(self.for_writing(rows))
            self.replace(self.count, 0, rows)
            assert stream.num_rows == self.count
        stream.close()

    def insert(self):
        first, rows = int(self.draw.integers(0, self.count + 1)), self.new(int(self.draw.integers(1, 90)))
        assert _native.insert_rows(self.path, 1, first, self.for_writing(rows), **self.most_heap())
        self.replace(first, 0, rows)

    def update(self):
        first = int(self.draw.integers(0, self.count))
        count = int(self.draw.integers(1, self.count - first + 1))
        names = [name for name in self.forms if self.draw.integers(2)] or list(self.forms)
        rows = self.new(count, names)
        assert _native.update_rows(self.path, 1, first, self.for_writing(rows), **self.most_heap())
        self.replace(first, count, rows, names)

    def delete(self):
        first, count = int(self.draw.integers(0, self.count)), int(self.draw.integers(1, 90))
        _native.delete_rows(self.path, 1, first, count)
        self.replace(first, count, dict.fromkeys(self.forms, []))

    def fail(self):
        """What cannot be done leaves the file as it was."""
        before, name = Path(self.path).read_bytes(), next(iter(self.forms))
        rows = self.for_writing(self.new(3))
        for change in (
            lambda: _native.append_rows(self.path, 1, {"other": rows[name]}),
            lambda: _native.append_rows(self.path, 1, rows | {name: np.zeros((3, 2, 2, 2), "c16")}),
            lambda: _native.insert_rows(self.path, 1, 0, rows | {"other": rows[name]}),
            lambda: _native.update_rows(self.path, 1, self.count, rows),
            lambda: _native.delete_rows(self.path, 1, self.count, 1),
            lambda: _native.drop_columns(self.path, 1, [name, "other"]),
            lambda: _native.rename_columns(self.path, 1, {name: "A", "other": "B"}),
            lambda: _native.TableStream(self.path, 1).write({"other": rows[name]}),
        ):
            with pytest.raises((RuntimeError, ValueError, TypeError)):
                change()
        _native.TableStream(self.path, 1).close()
        assert Path(self.path).read_bytes() == before

    def drop(self):
        names = list(self.draw.permutation(list(self.forms))[: int(self.draw.integers(1, len(self.forms)))])
        _native.drop_columns(self.path, 1, names)
        for name in names:
            del self.rows[name], self.forms[name]

    def rename(self):
        names = {name: name + "X" for name in self.forms if self.draw.integers(2)}
        _native.rename_columns(self.path, 1, names)
        for column in ("rows", "forms"):
            setattr(self, column, {names.get(name, name): value for name, value in getattr(self, column).items()})

    def write_cards(self):
        cards = [(f"K{i}", int(self.draw.integers(99)), "a comment") for i in range(int(self.draw.integers(1, 50)))]
        _native.write_cards(self.path, 1, cards)

    def change(self, name=None):
        """Do this, or something at random, and tell what it was."""
        names = ["append", "stream", "insert", "rename", "write_cards", "fail"]
        names += ["update", "delete"] * (self.count > 0) + ["drop"] * (len(self.forms) > 1)
        name = name or str(self.draw.choice(names))
        getattr(self, name)()
        return name


def plain(rows):
    """Rows as every program should read them. No program tells the blanks at the end of a text from nothing."""
    rows = [row.decode() if isinstance(row, bytes) else row for row in rows]
    return [row.rstrip() if isinstance(row, str) else np.asarray(row).tolist() for row in rows]


def same(form, found, rows):
    """Whether these are the rows. CFITSIO does not always read the closest number to a text."""
    if form in ("E16.8", "E24.16"):
        return np.allclose(np.array(found, "f8"), rows, rtol=1e-7 if form == "E16.8" else 1e-14, atol=0)
    return plain(found) == plain(rows)


def read_by_torchfits(path, forms):
    found = {}
    for name, column in _native.Table(str(path), 1).read().items():
        if isinstance(column, tuple):
            found[name] = [column[0][start:end] for start, end in zip(column[1], column[1][1:])]
        else:
            found[name] = [bytes(row) if forms[name] in ("8A", "A8") else row for row in column.numpy()]
    return found


def read_by_astropy(path, _):
    with fits.open(path, memmap=False) as file:
        table = file[1].data
        assert len(table) == file[1].header["NAXIS2"]
        return {name: list(table[name]) for name in table.columns.names}


def read_by_cfitsio(path, forms):
    with fitsio.FITS(str(path), vstorage="object") as file:
        # fitsio writes past the end of its memory when an ASCII table has texts.
        names = [name for name in file[1].get_colnames() if forms[name] != "A8"]
        # It cannot read nothing.
        rows = file[1].read(columns=names) if names and file[1].get_nrows() else dict.fromkeys(names, [])
        return {name: list(rows[name]) for name in names} | {name: None for name in forms if name not in names}


def put_gap(path, size, is_counted):
    """Put so many bytes between the rows of the table and its heap, which nobody but THEAP tells of. The FITS standard
    counts them in PCOUNT. CFITSIO writes files where they are not counted, and looks for the next HDU accordingly."""
    _, start, _, header = _native.read_places(str(path))[1]
    header = fits.Header.fromstring(header.decode())
    rows, heap = header["NAXIS1"] * header["NAXIS2"], header["PCOUNT"]
    header["PCOUNT"], header["THEAP"] = heap + size * is_counted, rows + size
    before, data = path.read_bytes()[:2880], path.read_bytes()[start:]
    data = data[:rows] + b"?" * size + data[rows:][:heap]
    path.write_bytes(before + header.tostring().encode() + data + bytes(-len(data) % 2880))


@pytest.mark.parametrize("kind", ["binary", "ASCII"])
def test_random_changes(tmp_path, kind):
    path = tmp_path / "a.fits"
    for seed in range(TABLES):
        draw = np.random.default_rng(seed)
        forms = draw.choice(BINARY if kind == "binary" else list(ASCII), draw.integers(1, 7))
        table = Table(path, {f"C{i}": str(form) for i, form in enumerate(forms)}, draw, int(draw.integers(0, 300)))
        schema = {name: {"format": "1" + form if form[0] == "P" else form} for name, form in table.forms.items()}
        has_sums, is_followed = seed % 2 == 0, seed % 4 < 2
        rows = table.for_writing(table.rows)
        _native.write_table(str(path), rows, schema=schema, ascii=kind == "ASCII", checksum=has_sums, replace=True)
        has_arrays = any(form[0] == "P" for form in table.forms.values())
        gap = str(draw.choice(["", "counted", "not counted"])) if has_arrays else ""
        if gap:
            put_gap(path, int(draw.integers(1, 7000)), gap == "counted")
            if has_sums:
                _native.write_checksums(str(path), 1)
        pixels = np.arange(600, dtype="i2").reshape(20, 30)
        if is_followed:
            _native.write_file(str(path), [{"data": pixels, "header": {}}], at_end=True)
            assert np.array_equal(_native.read_image(str(path), 2), pixels), (seed, gap)
            with torchfits.open_image(path, hdu=2) as image:
                assert np.array_equal(image.cutouts([[0, 0]], *pixels.shape)[0], pixels), (seed, gap)
        done = [gap]
        for step in range(8):
            # Astropy finds nothing behind a gap that is not counted. The change of rows closes it.
            done.append(table.change("append" if step == 0 and gap == "not counted" else None))
            # Astropy cannot read an ASCII table without rows.
            has_others = step % 4 == 3 and (table.count > 0 or kind == "binary")
            for read in (read_by_torchfits, read_by_astropy, read_by_cfitsio)[: 3 if has_others else 1]:
                found = read(path, table.forms)
                assert found.keys() == table.forms.keys(), (seed, done, read.__name__)
                for name, form in table.forms.items():
                    is_right = found[name] is None or same(form, found[name], table.rows[name])
                    assert is_right, (seed, done, read.__name__, form)
        with fits.open(path, checksum=True) as file:
            assert len(file) == 2 + is_followed, (seed, done)
            assert not is_followed or np.array_equal(file[2].data, pixels), (seed, done)
        assert _native.verify_checksums(str(path), 1) == ((1, 1) if has_sums else (0, 0)), (seed, done)
        assert path.stat().st_size % 2880 == 0, (seed, done)


ROW = np.dtype([("I", ">i4"), ("V", ">i4", 2), ("U", ">i4", 2)])  # a number and two descriptors
ELEMENTS = {"V": ">i2", "U": ">i4"}


def with_heap(path, places, heap, gap=0):
    """A table whose rows have a number and arrays of two types, at these places in the heap: (count, offset).

    Between the rows and the heap are `gap` bytes. The standard counts them in PCOUNT. With a negative one, THEAP points
    into the rows."""
    rows = np.zeros(len(places), ROW)
    rows["I"], rows["V"], rows["U"] = np.arange(len(places)), places[:, 0], places[:, 1]
    cards = [("XTENSION", "BINTABLE"), ("BITPIX", 8), ("NAXIS", 2), ("NAXIS1", ROW.itemsize), ("NAXIS2", len(rows))]
    cards += [("PCOUNT", max(gap, 0) + len(heap)), ("GCOUNT", 1), ("TFIELDS", 3), ("TTYPE1", "I"), ("TFORM1", "J")]
    cards += [("TTYPE2", "V"), ("TFORM2", "1PI(9)"), ("TTYPE3", "U"), ("TFORM3", "1PJ(9)")]
    cards += [("THEAP", rows.nbytes + gap)] * (gap != 0)
    header = fits.PrimaryHDU().header.tostring() + fits.Header(cards).tostring()
    data = rows.tobytes() + b"?" * gap + heap
    path.write_bytes(header.encode() + data + bytes(-len(data) % 2880))


def read_heap(path):
    """The rows of such a table, with None for an array that is not in the heap."""
    _, data, end, header = _native.read_places(str(path))[1]
    header = fits.Header.fromstring(header.decode())
    size = header["NAXIS2"] * ROW.itemsize
    content = path.read_bytes()[data:end]
    rows, heap = np.frombuffer(content[:size], ROW), content[: size + header["PCOUNT"]][header.get("THEAP", size) :]

    def array(name, count, offset):
        there = heap[offset:][: count * np.dtype(ELEMENTS[name]).itemsize]
        is_there = count == 0 or offset >= 0 and len(there) == count * np.dtype(ELEMENTS[name]).itemsize
        return np.frombuffer(there, ELEMENTS[name]).tolist() if is_there else None

    return [[int(row["I"]), *(array(name, *map(int, row[name])) for name in ELEMENTS)] for row in rows]


CHANGES = {
    "append": lambda path, new: _native.append_rows(path, 1, new),
    "append with longer descriptors": lambda path, new: _native.append_rows(path, 1, new, most_heap=0),
    "insert": lambda path, new: _native.insert_rows(path, 1, 1, new),
    "update": lambda path, new: _native.update_rows(path, 1, 1, new),
    "delete": lambda path, new: _native.delete_rows(path, 1, 1, 1),
    "drop": lambda path, new: _native.drop_columns(path, 1, ["U"]),
    "card": lambda path, new: _native.write_cards(path, 1, [("A", 1, "")]),
}


@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("gap", [10, 3000, -50])
def test_a_gap_before_the_heap(tmp_path, gap, change):
    """It counts once, although THEAP and PCOUNT both have it. Otherwise the HDUs behind the table would be lost. And a
    heap without a byte begins behind the rows, whatever THEAP says."""
    path, last = tmp_path / "a.fits", np.arange(9, dtype="i2").reshape(3, 3)
    heap = np.arange(3, dtype=">i2").tobytes() + np.arange(3, 5, dtype=">i4").tobytes()
    places = np.array([[[1, 0], [1, 6]], [[0, 0], [0, 0]], [[2, 2], [1, 10]]])
    is_empty = gap < 0
    with_heap(path, places * (not is_empty), b"" if is_empty else heap, gap)
    path.write_bytes(path.read_bytes() + fits.ImageHDU(last).header.tostring().encode() + last.astype(">i2").tobytes())
    path.write_bytes(path.read_bytes() + bytes(-path.stat().st_size % 2880))
    assert len(_native.read_places(str(path))) == 3
    old = [[i, [], []] for i in range(3)] if is_empty else [[0, [0], [3]], [1, [], []], [2, [1, 2], [4]]]
    new = {"I": np.array([7, 8], "i4"), "V": [np.arange(3, dtype="i2")] * 2, "U": [np.arange(4, dtype="i4")] * 2}
    more = [[7, [0, 1, 2], [0, 1, 2, 3]], [8, [0, 1, 2], [0, 1, 2, 3]]]
    CHANGES[change](str(path), new)
    rows = {"insert": old[:1] + more + old[1:], "update": old[:1] + more, "delete": old[::2]}
    rows = rows.get(change, old + more if change.startswith("append") else old)
    names = "IV" if change == "drop" else "IVU"
    for read in (read_by_torchfits, read_by_astropy, read_by_cfitsio):
        found = [plain(column) for column in read(path, dict.fromkeys(names)).values()]
        assert [list(row) for row in zip(*found)] == [row[: len(names)] for row in rows], read.__name__
    with fits.open(path) as file:
        assert np.array_equal(file[2].data, last)
        file.verify("exception")


@pytest.mark.parametrize("change", ["append", "insert", "update", "delete"])
@pytest.mark.parametrize("gap", [0, 6, 4001])
def test_checksums_know_of_bytes_behind_the_rows(tmp_path, gap, change):
    """No column has arrays there, but PCOUNT counts them. They move with the rows, or go away. A sum has words of four
    bytes, and hears nothing of a move by whole words."""
    path, new = str(tmp_path / "a.fits"), {"I": np.array([7001, -8, 9], "i2")}
    _native.write_table(path, {"I": np.arange(1, 6, dtype="i2")}, replace=True)
    put_gap(tmp_path / "a.fits", gap, True)
    _native.write_checksums(path, 1)
    CHANGES[change](path, new)
    assert _native.verify_checksums(path, 1) == (1, 1)
    rows = {"append": [1, 2, 3, 4, 5, 7001, -8, 9], "insert": [1, 7001, -8, 9, 2, 3, 4, 5]}
    rows |= {"update": [1, 7001, -8, 9, 5], "delete": [1, 3, 4, 5]}
    with fits.open(path, checksum=True) as file:
        assert file[1].data["I"].tolist() == rows[change]


@pytest.mark.parametrize("heap", [b"", bytes(10)], ids=["no heap", "a heap"])
@pytest.mark.parametrize("theap", [-5, 0, 3, 5000])
def test_rows_belong_to_their_table_whatever_theap_says(tmp_path, theap, heap):
    """If it points into them, the table seemed to end there. So nobody found the HDUs behind it, and whoever wanted to
    add one got the advice to cut off the last rows."""
    path, last = tmp_path / "a.fits", np.arange(9, dtype="i2").reshape(3, 3)
    with_heap(path, np.zeros((300, 2, 2), int), heap, gap=theap - 300 * ROW.itemsize)
    before = path.read_bytes()
    for _ in range(2):
        _native.write_file(str(path), [{"data": last}], at_end=True)
    assert path.read_bytes().startswith(before)
    assert _native.read_num_hdus(str(path)) == 4
    assert np.array_equal(_native.read_image(str(path), 3), last)
    with fits.open(path) as file:
        assert len(file) == 4 and np.array_equal(file[3].data, last)


def test_arrays_that_share_bytes_or_are_nowhere(tmp_path):
    path = tmp_path / "a.fits"
    for seed in range(60):
        draw = np.random.default_rng(seed)
        count, heap = int(draw.integers(1, 40)), draw.bytes(int(draw.integers(0, 300)))
        places = draw.integers(0, 8, (count, 2, 2))
        for i, element in enumerate(ELEMENTS.values()):
            sizes = places[:, i, 0] * np.dtype(element).itemsize
            places[:, i, 0] *= sizes <= len(heap)
            # Any byte of the heap can belong to several arrays, or to none.
            places[:, i, 1] = draw.integers(0, len(heap) - sizes * (sizes <= len(heap)) + 1)
        is_sound = seed % 3 > 0
        if not is_sound:
            # An array that is outside of the heap, and one without elements that is nowhere.
            places[draw.integers(0, count), draw.integers(0, 2)] = (3, 5000)
            places[draw.integers(0, count), draw.integers(0, 2)] = (0, -7)
        with_heap(path, places, heap, gap=(0, 0, 0, 10, 5000)[seed % 5])
        rows = read_heap(path)
        if draw.integers(2):
            _native.write_file(str(path), [{"data": np.arange(9, dtype="i2").reshape(3, 3), "header": {}}], at_end=True)
        for step in range(4):
            what = str(draw.choice(["append", "insert", "update", "delete"]))
            first, some = int(draw.integers(0, len(rows))), int(draw.integers(1, 9))
            some = min(some, len(rows) - first) if what == "update" else some
            arrays = [[draw.integers(0, 99, draw.integers(0, 9)) for _ in ELEMENTS] for _ in range(some)]
            new = [[int(draw.integers(99)), *two] for two in arrays]
            columns = {"I": np.array([row[0] for row in new], "i4")}
            columns |= {name: [row[i].astype(ELEMENTS[name][1:]) for row in new] for i, name in enumerate(ELEMENTS, 1)}
            new = [[number, *(array.tolist() for array in arrays)] for number, *arrays in new]
            if what == "append":
                _native.append_rows(str(path), 1, columns)
                rows += new
            elif what == "insert":
                _native.insert_rows(str(path), 1, first, columns)
                rows[first:first] = new
            elif what == "update":
                _native.update_rows(str(path), 1, first, columns)
                rows[first : first + some] = new
            elif len(rows) > some:
                _native.delete_rows(str(path), 1, first, some)
                del rows[first : first + some]
            assert read_heap(path) == rows, (seed, step, what)
        if all(array is not None for row in rows for array in row):
            for read in (read_by_torchfits, read_by_astropy, read_by_cfitsio):
                found = [plain(column) for column in read(path, dict.fromkeys("IVU")).values()]
                assert [list(row) for row in zip(*found)] == rows, (seed, read.__name__)


@pytest.mark.parametrize("where", ["between", "last"])
def test_a_column_without_room_for_descriptors(tmp_path, where):
    """The format 0PJ has cells of no bytes. Whatever is written into them must not end up in the column behind."""
    path, names = str(tmp_path / "a.fits"), ["A", "V", "B", "W"] if where == "between" else ["A", "B", "W", "V"]
    cards = [("XTENSION", "BINTABLE"), ("BITPIX", 8), ("NAXIS", 2), ("NAXIS1", 16), ("NAXIS2", 2), ("PCOUNT", 0)]
    cards += [("GCOUNT", 1), ("TFIELDS", 4)]
    for i, name in enumerate(names, 1):
        cards += [(f"TTYPE{i}", name), (f"TFORM{i}", {"V": "0PJ", "W": "1PK"}.get(name, "J"))]
    header, old = fits.PrimaryHDU().header.tostring() + fits.Header(cards).tostring(), [0, 1, 0, 0, 2, 3, 0, 0]
    (tmp_path / "a.fits").write_bytes(header.encode() + np.array(old, ">i4").tobytes().ljust(2880, b"\0"))

    def rows():
        found = _native.Table(path, 1).read()
        assert len(found["V"][0]) == 0
        return list(zip(found["A"].tolist(), found["B"].tolist()))

    new = {"A": np.array([5, 6]), "V": [np.zeros(0, "i4")] * 2, "B": np.array([7, 8])}
    _native.append_rows(path, 1, new)
    _native.append_rows(path, 1, new, most_heap=0)
    _native.insert_rows(path, 1, 1, new)
    _native.update_rows(path, 1, 0, {"V": new["V"]})
    _native.append_rows(path, 1, new | {"W": [np.arange(4)] * 2})
    _native.update_rows(path, 1, 8, {"W": [np.arange(3)] * 2})
    stream = _native.TableStream(path, 1)
    stream.write(new)
    stream.close()
    wanted = [(0, 1), (5, 7), (6, 8), (2, 3), *[(5, 7), (6, 8)] * 4]
    assert rows() == wanted
    assert _native.Table(path, 1).read(["W"])["W"][0].tolist() == [0, 1, 2] * 2
    wrong = new | {"V": [np.zeros(0, "i4"), np.arange(3, dtype="i4")]}
    for change, at in ((_native.append_rows, ()), (_native.insert_rows, (0,)), (_native.update_rows, (0,))):
        with pytest.raises(RuntimeError, match="no room for arrays in the format '0PJ.*' for V"):
            change(path, 1, *at, wrong)
    assert rows() == wanted


@pytest.mark.parametrize("is_last", [True, False])
def test_rows_without_bytes(tmp_path, is_last):
    """They are no more than a number in the header, and go away as they came, also at the end of a file."""
    path = str(tmp_path / "a.fits")
    _native.write_file(path, [{"data": np.arange(9)}])
    cards = [("XTENSION", "BINTABLE"), ("BITPIX", 8), ("NAXIS", 2), ("NAXIS1", 0), ("NAXIS2", 5), ("PCOUNT", 0)]
    cards += [("GCOUNT", 1), ("TFIELDS", 1), ("TTYPE1", "A"), ("TFORM1", "0E")]
    others = [] if is_last else [fits.ImageHDU(np.arange(9)).header.tostring().encode() + bytes(2880)]
    _native.assemble_file(path, [fits.Header(cards).tostring().encode(), *others], at_end=True)
    behind = [part[-1] for part in _native.read_places(path)[2:]]
    for first, count, left in ((1, 1, 4), (2, 9, 2), (0, 2, 0)):
        _native.delete_rows(path, 1, first, count)
        assert _native.Table(path, 1).read()["A"].shape == (left, 0)
    _native.insert_rows(path, 1, 0, {"A": np.zeros((3, 0), "f4")})
    assert _native.Table(path, 1).read()["A"].shape == (3, 0)
    assert [part[-1] for part in _native.read_places(path)[2:]] == behind


@pytest.mark.parametrize("what", ["image", "table"])
def test_the_tiles_of_a_compressed_hdu_are_no_rows(tmp_path, what):
    """Whoever adds or removes some of them ruins the image or the table that they are parts of."""
    path = str(tmp_path / "a.fits")
    if what == "image":
        _native.write_file(path, [{"data": np.arange(64, dtype="i2").reshape(8, 8)}], algorithm="RICE_1")
        [name] = _native.read_colnames(path, 1)
    else:
        fits.BinTableHDU.from_columns([fits.Column("A", "1QB", array=[np.arange(9)] * 3)]).writeto(path)
        fits.setval(path, "ZTABLE", value=True, ext=1)
        name = "A"
    before, new = (tmp_path / "a.fits").read_bytes(), {name: [np.zeros(3, "u1")]}
    assert _native.append_plain(path, 1, new) is False
    changes = [("append_rows", new), ("insert_rows", 0, new), ("update_rows", 0, new), ("delete_rows", 0, 1)]
    changes += [("drop_columns", [name]), ("rename_columns", {name: "B"}), ("TableStream",)]
    for change, *arguments in changes:
        with pytest.raises(RuntimeError, match=f"HDU 1 of .*a.fits is a compressed {what}. Its rows are tiles"):
            getattr(_native, change)(path, 1, *arguments)
    assert (tmp_path / "a.fits").read_bytes() == before


def test_a_dropped_column_takes_its_long_unit_with_it(tmp_path):
    """Cards CONTINUE that stay would lengthen the text of the card before them, whatever that belongs to."""
    path, unit = str(tmp_path / "a.fits"), "a long unit " * 9 + "end"
    schema = {"A": {"format": "J", "unit": unit}, "B": {"format": "J", "unit": unit + "!"}, "C": {"format": "J"}}
    cards = [("NOTE", unit, ""), ("LAST", 5, "")]
    _native.write_table(path, {name: np.arange(3) for name in schema}, schema=schema, cards=cards)
    _native.write_cards(path, 1, [("TUNIT3", unit + "?", "a comment")])
    _native.drop_columns(path, 1, ["C", "A"])
    with fits.open(path) as file:
        file.verify("exception")
        header = file[1].header
        assert (header["TUNIT1"], header["NOTE"], header["LAST"]) == (unit + "!", unit, 5)
        assert "TUNIT2" not in header
        assert header.tostring().count("CONTINUE") == 2


@pytest.mark.parametrize("atomic", [False, True])
def test_other_hdus_keep_their_bytes(tmp_path, atomic):
    """Also when their headers do not say how long their arrays are, which CFITSIO adds to all HDUs that it passes."""
    path, before = str(tmp_path / "a.fits"), tmp_path / "before.fits"
    with_heap(before, np.array([[[1, 0], [1, 6]], [[2, 2], [1, 10]]]), bytes(range(14)))
    primary, table = (before.read_bytes()[start:end] for start, _, end, _ in _native.read_places(str(before)))
    table = table.replace(b"(9)  '", b"     '").replace(b"END" + b" " * 80, b"A       = 5".ljust(80) + b"END")
    image = fits.ImageHDU(np.zeros(3), name="IMAGE").header.tostring().encode() + bytes(2880)
    before.write_bytes(primary + table * 3 + image)
    new, how = {"I": np.arange(2), "V": [np.arange(20)] * 2}, {"atomic": atomic}
    changes = {
        "append": lambda: _native.append_rows(path, 2, new, **how),
        "insert": lambda: _native.insert_rows(path, 2, 1, new, **how),
        "update": lambda: _native.update_rows(path, 2, 0, new, **how),
        "delete": lambda: _native.delete_rows(path, 2, 0, 1, **how),
        "drop": lambda: _native.drop_columns(path, 2, ["V"], **how),
        "rename": lambda: _native.rename_columns(path, 2, {"V": "W"}, **how),
        "cards": lambda: _native.write_cards(path, 2, [(f"A{i}", i) for i in range(99)], **how),
        "delete a card": lambda: _native.delete_key(path, 2, "A", **how),
        "checksums": lambda: _native.write_checksums(path, 2, **how),
        "box": lambda: _native.write_box(path, 4, [0], np.ones(2)),
    }
    old = parts(before)
    for name, change in changes.items():
        (tmp_path / "a.fits").write_bytes(before.read_bytes())
        change()
        changed = [number for number, pair in enumerate(zip(old, parts(path), strict=True)) if pair[0] != pair[1]]
        assert changed == [4 if name == "box" else 2], name


def put_behind(path, cards):
    """Put cards into the first extension, in place of END and the blanks behind it."""
    content = bytearray(path.read_bytes())
    end = content.index(b"END" + b" " * 77, 2880)
    text = b"".join(card.ljust(80).encode() for card in [*cards, "END"])
    assert not content[end + 80 : end + len(text)].strip()
    content[end : end + len(text)] = text
    path.write_bytes(content)


@pytest.mark.parametrize("change", ["append", "insert", "delete", "drop"])
def test_a_header_that_gives_its_sizes_twice(tmp_path, change):
    """The first card of a size counts, so it is the one that changes, and the other one stays as it is. Of two cards
    THEAP, the last one counts for some readers, so both change."""
    path = tmp_path / "a.fits"
    with_heap(path, np.array([[[1, 0], [1, 6]], [[0, 0], [0, 0]], [[2, 2], [1, 10]]]), bytes(range(1, 15)))
    before = [plain(column) for column in read_by_torchfits(path, dict.fromkeys("IVU")).values()]
    twice = ["PCOUNT  = 344", "NAXIS1  = 7", "NAXIS2  = 77", "TFIELDS = 1"]
    put_behind(path, ["THEAP   = 5", *twice, "THEAP   = 60"])
    new = {"I": np.array([7, 8], "i4"), "V": [np.arange(3, dtype="i2")] * 2, "U": [np.arange(4, dtype="i4")] * 2}
    CHANGES[change](str(path), new)
    names = "IV" if change == "drop" else "IVU"
    found = [plain(column) for column in read_by_torchfits(path, dict.fromkeys(names)).values()]
    more = [[7, 8], [[0, 1, 2]] * 2, [[0, 1, 2, 3]] * 2]
    for old, added, column in zip(before, more, found, strict=False):
        rows = {"append": old + added, "insert": old[:1] + added + old[1:], "delete": old[::2], "drop": old}
        assert column == rows[change]
    _, _, _, header = _native.read_places(str(path))[1]
    text = [header[at : at + 80].decode().rstrip() for at in range(0, len(header), 80)]
    assert [card for card in text if card in twice] == twice
    heaps = [int(card[10:]) for card in text if card.startswith("THEAP")]
    assert heaps == [{"append": 100, "insert": 100, "delete": 40, "drop": 36}[change]] * 2


def test_cards_with_odd_names_follow_their_column(tmp_path):
    """The `=` can come right behind the name, and HIERARCH can come before it."""
    path = tmp_path / "a.fits"
    _native.write_table(str(path), {name: np.arange(3) + i for i, name in enumerate("ABC")})
    path.write_bytes(path.read_bytes().replace(b"TTYPE3  = 'C       '", b"TTYPE3='C'          "))
    put_behind(path, ["HIERARCH TUNIT3 = 'Jy'", "TUNIT3456 = 'no'", "HIERARCH TUNIT3 long = 3"])
    _native.drop_columns(str(path), 1, ["B"])
    _, _, _, header = _native.read_places(str(path))[1]
    text = [header[at : at + 80].decode().rstrip() for at in range(0, len(header), 80)]
    names = [card for card in text if card.startswith("TTYPE")]
    assert len(names) == 2 and names[1].startswith("TTYPE2='C' ")
    end = text.index("END")
    assert text[end - 3 : end] == ["HIERARCH TUNIT2 = 'Jy'", "TUNIT3456 = 'no'", "HIERARCH TUNIT3 long = 3"]
    found = read_by_torchfits(path, dict.fromkeys("AC"))
    assert [plain(column) for column in found.values()] == [[0, 1, 2], [2, 3, 4]]


def parts(path):
    """The bytes of each HDU."""
    with open(path, "rb") as file:
        content = file.read()
    return [content[start:end] for start, _, end, _ in _native.read_places(str(path))]


def test_bytes_that_no_column_has_stay_as_they_are(tmp_path):
    """Two columns of an ASCII table can have the same bytes, as many as a row has together, and others have none."""
    path, spare = tmp_path / "a.fits", tmp_path / "before.fits"
    columns = [("TTYPE1", "A"), ("TBCOL1", 1), ("TFORM1", "A4"), ("TTYPE2", "B"), ("TBCOL2", 1), ("TFORM2", "A4")]
    cards = [("XTENSION", "TABLE"), ("BITPIX", 8), ("NAXIS", 2), ("NAXIS1", 8), ("NAXIS2", 2), ("PCOUNT", 0)]
    header = fits.Header([*cards, ("GCOUNT", 1), ("TFIELDS", 2), *columns]).tostring().encode()
    fits.PrimaryHDU().writeto(spare)
    start = spare.stat().st_size + len(header)
    path.write_bytes(spare.read_bytes() + header + b"aaaa1234bbbb5678".ljust(2880))
    _native.update_rows(str(path), 1, 0, {"A": ["c", "d"], "B": ["c", "d"]})
    _native.append_rows(str(path), 1, {"A": ["e"], "B": ["e"]})
    assert path.read_bytes()[start:] == b"c   1234d   5678e       ".ljust(2880)
