"""Everything that somebody can give as a column: numbers in any order of bytes and with gaps, tensors, lists, texts of
any kind, arrays of any length in one piece or in many. The file has the bytes that Python makes of the same values."""

import os
import re

import numpy as np
import pytest
from astropy.io import fits

from torchfits import _native

torch = pytest.importorskip("torch")

# How many random tables there are.
TABLES = int(os.environ.get("TORCHFITS_NEW_TABLES", 400))
# The types of numbers, and the letters that columns have for them.
LETTERS = {"?": "L", "u1": "B", "i2": "I", "i4": "J", "i8": "K", "f4": "E", "f8": "D", "c8": "C", "c16": "M"}
# Those that a file has only with an offset, so that it has another type.
OTHERS = {"i1": "u1", "u2": "i2", "u4": "i4", "u8": "i8"}
WITH_OFFSET = {"i1": "S", "u2": "U", "u4": "V", "u8": "W"}
PRINTABLE = np.arange(32, 127, dtype="u1")


class Ragged:
    """Arrays of any length, all in one: its values, where each row begins, and where the last one ends."""

    def __init__(self, values, starts):
        self._fits_ragged = values, starts


class Fixed:
    """Texts of the same size, whose bytes are the rows of an array."""

    def __init__(self, texts):
        self._fits_fixed_bytes = texts

    def tolist(self):
        return [bytes(text).decode() for text in self._fits_fixed_bytes]


# ---- any memory ----


def disguised(random, values, *, only_native=False):
    """The same numbers, which lie in memory in another way."""
    gaps = np.zeros((2 * len(values) + 1, *values.shape[1:]), values.dtype)
    gaps[1::2] = values
    ways = [
        lambda: values,
        lambda: gaps[1::2],
        lambda: values[::-1].copy()[::-1],
        lambda: np.asfortranarray(values),
        lambda: np.frombuffer(b"\0" + values.tobytes(), values.dtype, offset=1).reshape(values.shape),
        lambda: torch.from_numpy(values.copy()),
        lambda: torch.from_numpy(gaps)[1::2],
        lambda: torch.from_numpy(values.T.copy()).T if values.ndim == 2 else values,
    ]
    if not only_native:
        ways.append(lambda: values.astype(values.dtype.newbyteorder()))
        ways.append(lambda: gaps[1::2].astype(values.dtype.newbyteorder()))
    return ways[random.integers(len(ways))]()


class Column:
    """A column of random values. `cells` are the bytes that a file has for each row."""

    def __init__(self, random):
        self.dtype = str(random.choice([*LETTERS, *OTHERS, "X", "A"]))
        self.is_ragged = random.random() < 0.3
        self.repeat = int(random.choice([1, 1, 2, 3, 6, 9, 20]))
        self.letter = LETTERS.get(self.dtype) or WITH_OFFSET.get(self.dtype) or self.dtype
        self.raw = np.dtype(OTHERS.get(self.dtype) or (self.dtype if self.dtype not in ("X", "A") else "u1"))
        self.form = f"1{random.choice(['P', 'Q'])}{self.letter}" if self.is_ragged else f"{self.repeat}{self.letter}"
        self.null = None
        if self.raw.kind in "iu" and self.letter not in "XA" and random.random() < 0.5:
            self.null = int(random.choice([np.iinfo(self.raw).min, np.iinfo(self.raw).max, 0]))

    @property
    def width(self):
        """The bytes of a cell."""
        return (self.repeat + 7) // 8 if self.dtype == "X" else self.repeat * self.raw.itemsize

    @property
    def schema(self):
        return {"format": self.form} | ({} if self.null is None else {"null": self.null})

    def numbers(self, random, shape):
        """Numbers as the file has them, and the values that they stand for."""
        if self.dtype in "?X":
            values = random.random(shape) < 0.5
            return values, values
        bits = random.integers(0, 256, (int(np.prod(shape)), self.raw.itemsize), "u1")
        raw = bits.view(self.raw).reshape(shape)
        if self.raw.kind in "fc":
            raw = np.nan_to_num(raw, nan=1.5)
        if self.dtype not in OTHERS:
            return raw, raw
        size = self.raw.itemsize
        return raw, (raw.view(f"u{size}") ^ np.array(1 << 8 * size - 1, f"u{size}")).view(self.dtype)

    def bytes(self, raw):
        if self.dtype == "?":
            return np.where(raw, b"T", b"F").tobytes()
        if self.dtype == "X":
            return np.packbits(raw).tobytes()
        return raw.astype(raw.dtype.newbyteorder(">")).tobytes()

    def missing(self, count):
        """The cells of a column that has no values at all, if it can have none."""
        if self.is_ragged or (self.null is None and self.raw.kind not in "fc"):
            return None
        cell = b"\xff" * self.raw.itemsize if self.raw.kind in "fc" else self.bytes(np.array(self.null, self.raw))
        return [cell * self.repeat] * count

    def rows(self, random, count, is_raw):
        """The cells of so many rows, what somebody gives for them, and which truth values are missing. If `is_raw`, the
        numbers are those of the file."""
        if self.dtype == "A":
            return *self.texts(random, count), None
        if self.is_ragged:
            sizes = random.choice([0, 0, 1, 2, 7, 8, 9, 300], count)
            pairs = [self.numbers(random, (size,)) for size in sizes]
            return (
                [self.bytes(raw) for raw, _ in pairs],
                self.arrays(random, [pair[not is_raw] for pair in pairs]),
                None,
            )
        raw, values = self.numbers(random, (count, self.repeat))
        cells = [self.bytes(row) for row in raw]
        values, nulls = raw if is_raw else values, None
        if self.repeat == 1 and random.random() < 0.7:
            values = values[:, 0]
        if self.dtype == "?" and random.random() < 0.3:
            is_null = random.random(values.shape) < 0.3
            pairs = zip(cells, is_null.reshape(count, -1))
            cells = [bytes(0 if null else byte for byte, null in zip(cell, row)) for cell, row in pairs]
            nulls = disguised(random, is_null)
        elif self.dtype in "?X" and random.random() < 0.3:
            values = values * random.integers(1, 256, values.shape, "u1")
        return cells, disguised(random, values), nulls

    def arrays(self, random, arrays):
        if random.random() < 0.5:
            return [disguised(random, array) for array in arrays]
        # Nobody asks for the values before the first row and behind the last one, which no column of any type can have.
        margin = [np.full(random.integers(0, 4), other, arrays[0].dtype) for other in (0, 1)]
        starts = np.cumsum([len(margin[0]), *map(len, arrays)], dtype="i8")
        return Ragged(np.concatenate([margin[0], *arrays, margin[1]]), disguised(random, starts, only_native=True))

    def texts(self, random, count):
        sizes = random.integers(0, self.repeat + 1, count)
        texts = [random.choice(PRINTABLE, size).tobytes() for size in sizes]
        if self.is_ragged:
            return texts, self.arrays(random, [np.frombuffer(text, "u1") for text in texts])
        way = random.integers(4)
        if way == 0:
            fill = [b"\0", b" "][random.integers(2)]
            size = max(map(len, texts))
            room = np.frombuffer(b"".join(text.ljust(size, fill) for text in texts), "u1").reshape(count, size)
            return texts, Fixed(room if random.random() < 0.5 else torch.from_numpy(room.copy()))
        if way == 1 and any(texts):
            return texts, [text.decode() if text else None for text in texts]
        given = [text.decode() if random.random() < 0.5 else text for text in texts]
        return texts, given[0] if count == 1 and way == 2 else tuple(given) if way == 3 else given


# ---- the file ----


def cells_of(path, columns):
    """The bytes of each cell of a table, and of each array."""
    with fits.open(path) as file:
        header, start = file[1].header, file[1].fileinfo()["datLoc"]
    data = path.read_bytes()[start:]
    row, rows = header["NAXIS1"], header["NAXIS2"]
    assert len(data) == -(-(row * rows + header["PCOUNT"]) // 2880) * 2880
    heap = data[header.get("THEAP", row * rows) :]
    table, at, found = np.frombuffer(data, "u1", row * rows).reshape(rows, row), 0, []
    for number, column in enumerate(columns, 1):
        repeat, letter = re.match(r"(\d*)([PQ]?)", header[f"TFORM{number}"]).groups()
        repeat = int(repeat or 1)
        width = {"P": 8, "Q": 16}.get(letter)
        width = width or ((repeat + 7) // 8 if column.dtype == "X" else repeat * column.raw.itemsize)
        cells = [bytes(cell) for cell in table[:, at : at + width]]
        if letter:
            places = [np.frombuffer(cell, f">i{width // 2}").tolist() for cell in cells]
            in_bytes = (lambda size: (size + 7) // 8) if column.dtype == "X" else column.raw.itemsize.__mul__
            cells = [heap[place:][: in_bytes(size)] for size, place in places]
        elif column.dtype == "A":
            cells = [cell.split(b"\0")[0] for cell in cells]
        at += width
        found.append(cells)
    assert at == row
    return found


def is_same(column, found, expected):
    """No program tells the blanks at the end of a text from nothing."""
    if column.dtype == "A" and not column.is_ragged:
        found, expected = ([cell.rstrip(b" ") for cell in cells] for cells in (found, expected))
    return found == expected


def missing_rows(random, columns, count):
    """The cells of some columns for which nobody gives any values, but never of all columns."""
    chosen = [name for name in columns if random.random() < 0.1][: len(columns) - 1]
    cells = {name: columns[name].missing(count) for name in chosen}
    return {name: missing for name, missing in cells.items() if missing}


def change_at_random(random, path, columns, rows):
    """Change the table in some way. Returns which way that was, the first row, the number of old rows that are gone,
    and the cells of the new ones."""
    how = str(random.choice(["append_rows", "append_plain", "insert_rows", "update_rows", "write", "write_bytes"]))
    count = int(random.choice([1, 2, 5, 30]))
    first = int(random.integers(0, rows + (how == "insert_rows"))) if how in ("insert_rows", "update_rows") else rows
    count = min(count, rows - first) if how == "update_rows" else count
    is_stream = how in ("write", "write_bytes")
    stored = [name for name in columns if is_stream or (how != "append_plain" and random.random() < 0.3)]
    made = {name: column.rows(random, count, name in stored) for name, column in columns.items()}
    cells = {name: cells for name, (cells, _, _) in made.items()}
    given = {name: values for name, (_, values, _) in made.items()}
    nulls = {name: nulls for name, (_, _, nulls) in made.items() if nulls is not None}
    if is_stream:
        stream = _native.TableStream(str(path), 1)
        if how == "write" or any(column.is_ragged for column in columns.values()):
            stream.write(given, nulls or None)
        else:
            full = [[cell.ljust(columns[name].width) for cell in cells[name]] for name in columns]
            stream.write_bytes(np.frombuffer(b"".join(b"".join(row) for row in zip(*full)), "u1").reshape(count, -1))
        assert stream.num_rows == rows + count
        stream.close()
    elif how != "append_plain" or nulls or not _native.append_plain(str(path), 1, given):
        missing = missing_rows(random, columns, count)
        cells |= missing
        given |= dict.fromkeys(missing)
        nulls = {name: mask for name, mask in nulls.items() if name not in missing}
        change = getattr(_native, how if how != "append_plain" else "append_rows")
        where = (first,) if how in ("insert_rows", "update_rows") else ()
        change(str(path), 1, *where, given, logical_nulls=nulls or None, stored=stored)
    return how, first, count if how == "update_rows" else 0, cells


def test_random_columns(tmp_path):
    """A new table, and some changes of it."""
    path = tmp_path / "a.fits"
    for seed in range(TABLES):
        random = np.random.default_rng(seed)
        columns = {f"C{i}": Column(random) for i in range(random.integers(1, 6))}
        count = int(random.choice([1, 2, 5, 30]))
        made = {name: column.rows(random, count, False) for name, column in columns.items()}
        _native.write_table(
            str(path),
            {name: given for name, (_, given, _) in made.items()},
            schema={name: column.schema for name, column in columns.items()},
            logical_nulls={name: nulls for name, (_, _, nulls) in made.items() if nulls is not None} or None,
            replace=True,
        )
        expected, steps = {name: cells for name, (cells, _, _) in made.items()}, ["write_table"]
        for is_last in (False, False, False, False, True):
            for (name, column), found in zip(columns.items(), cells_of(path, columns.values())):
                why = f"TORCHFITS_NEW_TABLES={seed + 1}: {name} {column.form} after {steps}"
                assert is_same(column, found, expected[name]), why
            if not is_last:
                how, first, gone, cells = change_at_random(random, path, columns, len(expected["C0"]))
                steps.append(how)
                for name, old in expected.items():
                    old[first : first + gone] = cells[name]


# ---- what cannot be a column ----


def wrong_columns():
    """Something for a new column, what the caller says about it, and what the error says."""
    ones, bits = np.ones(3, "i4"), np.ones((3, 9), bool)
    yield None, {}, "column 'c': cannot infer a FITS format from nothing but None"
    yield [], {}, "column 'c': cannot infer a FITS format from an empty sequence"
    yield range(3), {}, "column 'c': range is no tensor and has no buffer"
    yield [1, 2, 3], {}, "column 'c': int is no tensor and has no buffer"
    yield np.array(["a", "b", "c"]), {}, "column 'c': numbers of the format"
    yield torch.ones(3, requires_grad=True), {}, "column 'c': .*detach"
    yield torch.eye(3).to_sparse(), {}, "column 'c': .*strided"
    yield torch.ones(3, dtype=torch.float16), {}, "Unsupported table dtype: float16"
    yield np.zeros((3, 2, 2)), {}, r"Column 'c' must be 1D or 2D, got 3D \(shape 3x2x2\)"
    yield np.zeros((3, 0)), {}, r"Column 'c' has zero elements per row \(shape \(3, 0\)\)"
    yield np.ones(3), {"format": "A"}, r"column 'c' has a character TFORM \('A'\) but non-string values"
    yield ["a", "b", 5], {}, "column 'c' holds texts, and not int"
    yield (
        ["a", "b", "c"],
        {"format": "J"},
        "write_table expects numbers, not texts or arrays of different lengths, for c",
    )
    yield Fixed(np.full((3, 2), 65, "u1")), {"format": "J"}, "write_table expects numbers, not texts"
    yield [None, None, None], {}, "column 'c': cannot infer a FITS format from nothing but None"
    yield [None, None, None], {"format": "J"}, "No TNULL to fill column c"
    yield [None, None], {"format": "E"}, "Column row count mismatch: 'c' has 2 rows, not 3"
    yield ["a", "b", 5], {"format": "PA"}, "column 'c' holds texts, and not int"
    yield ["a", "b", "ä"], {"format": "PA"}, "column 'c'"
    yield Fixed(np.ones((3, 2))), {}, r"column 'c': fixed-width strings must be a C-contiguous \(rows, width\) uint8"
    yield Fixed(np.ones((3, 4), "u1")[:, ::2]), {}, "column 'c': fixed-width strings must be a C-contiguous"
    yield [ones, None, ones], {}, "column 'c': VLA column has a None row"
    yield [ones, bits, ones], {}, "column 'c': VLA column rows must be 1D"
    yield [ones, np.ones(3), ones], {}, "VLA column rows must share a single dtype"
    yield [ones] * 3, {"format": "3J"}, "write_table expects numbers, not texts or arrays of different lengths, for c"
    yield bits, {"format": "J"}, "Column 'c': schema format 'J' has 1 elements per row but the data has 9"
    yield bits, {"format": "9J"}, "column 'c': bool values do not go into a column with the format '9J'"
    yield ones, {"format": "Z"}, "Illegal binary table TFORMn datatype: 'Z'"
    yield ones, {"format": "9" * 20 + "J"}, "TFORM repeat count overflows long"
    yield ones, {"null": 1.5}, "column 'c': a null is a whole number, not 1.5"
    yield ones, {"null": 2**31}, "Column 'c': TNULL2 = 2147483648 is no number of its format '1J'"
    yield ones, {"bscale": "much"}, "'much' is no number"
    starts = np.array([0, 1, 1, 3])
    places = "column 'c': the places where arrays begin"
    yield Ragged(ones, starts.astype("i4")), {}, f"{places} have to be int64"
    yield Ragged(ones, starts[:, None]), {}, f"{places} have to be int64"
    for wrong in ([], [0, 1, 1, 4], [0, 2, 1, 3], [-1, 1, 1, 3], [1, 0, 0, -1]):
        yield Ragged(ones, np.array(wrong, "i8")), {}, f"{places} do not fit the arrays"
    for wrong in (ones[::2], ones.astype(">i4"), bits):
        yield Ragged(wrong, starts), {}, "column 'c': the arrays of all rows have to be one array without gaps"
    # Values that belong to no row do not matter, and the row is the one that has the wrong value.
    large = np.array([10**9, 1, 2, 10**9, 3, 10**9])
    yield Ragged(large, np.array([1, 3, 3, 5])), {"format": "PI"}, "The value 1000000000 of row 2 does not go into"
    yield Ragged(large, np.array([0, 1, 1, 3])), {"format": "PI"}, "The value 1000000000 of row 0 does not go into"


def test_wrong_columns(tmp_path):
    """The error names the column and says why. There is no new file, and an old one stays as it was."""
    path = tmp_path / "a.fits"
    for values, schema, why in wrong_columns():
        for is_old in (False, True):
            with pytest.raises((RuntimeError, TypeError, ValueError), match=why):
                columns = {"a": np.zeros(3), "c": values}
                _native.write_table(str(path), columns, schema={"a": {}, "c": schema}, replace=is_old)
            assert os.listdir(tmp_path) == ["a.fits"] * is_old
            assert not is_old or path.read_bytes() == b"old"
            path.write_bytes(b"old")
        path.unlink()


def wrong_ascii_columns():
    """What an ASCII table cannot have, though a binary table may have it."""
    two, nan = np.arange(2, dtype="i4"), np.array([1.5, np.nan, 2.5])
    for dtype in ("u2", "u4", "u8", "f2"):
        yield two.astype(dtype), {}, f"Unsupported table dtype: {np.dtype(dtype).name}"
    yield two.astype("c8"), {}, "ASCII table writing does not support complex columns"
    yield two.astype("c16"), {}, "ASCII table writing does not support complex columns"
    yield two.astype(bool), {}, r"ASCII table writing does not support logical \(bool\) columns"
    yield [two, two], {}, "Illegal ASCII table TFORMn datatype: '1PJ'"
    yield two, {"format": "J"}, "Illegal ASCII table TFORMn datatype: 'J'"
    yield np.ones((2, 2)), {}, "write_table repeat mismatch for c: column repeat=1 payload width=2"
    yield two * 1000, {"format": "I3"}, "The value 1000 of row 1 does not go into a column with TFORM = 'I3'"
    for dtype in ("f4", "f8", ">f4", ">f8"):
        yield np.array([1, -np.inf], dtype), {}, "column 'c': an ASCII table cannot store infinite values"
        yield nan.astype(dtype), {}, "column 'c' has null values, .* and the column has no TNULLn; give it one"
        short = {"format": "F8.2", "null": "NO NUMBER"}
        yield nan.astype(dtype), short, r"its TNULLn 'NO NUMBER' \(9 characters\) does not fit its 8-character field"


def test_the_text_of_a_null_may_fill_its_field(tmp_path):
    """And a shorter one gets spaces."""
    path, numbers = str(tmp_path / "a.fits"), np.array([1.5, np.nan, 2.5])
    for null in "MISSING!", "NONE":
        schema = {"c": {"format": "F8.2", "null": null}}
        _native.write_table(path, {"c": numbers}, schema=schema, ascii=True, replace=True)
        content = open(path, "rb").read()
        assert content[-2880:][:24] == b"    1.50" + null.encode().ljust(8) + b"    2.50"
        assert np.array_equal(_native.Table(path, 1).read()["c"], numbers, equal_nan=True)


@pytest.mark.parametrize("card", [{"bscale": 0.5}, {"bzero": 3.0}])
def test_columns_with_a_scale_have_the_numbers_as_they_are(tmp_path, card):
    """FITS has no letter for some types, and a TZERO of ours would be a second one."""
    path, letters = str(tmp_path / "a.fits"), {"i1": "I", "u2": "J", "u4": "K", "u8": "K", "i4": "J", "u1": "B"}
    for dtype, letter in letters.items():
        numbers = np.array([1, 2, 100], dtype)
        columns = {"I": numbers, "V": [numbers, numbers[:1], numbers]}
        _native.write_table(path, columns, schema=dict.fromkeys("IV", card), replace=True)
        with fits.open(path, disable_image_compression=True) as file:
            header, raw = file[1].header, file[1].data
        assert (header["TFORM1"], header["TFORM2"][:3]) == (f"1{letter}", f"1P{letter}"), dtype
        cards = {"bscale": ("TSCAL", "TZERO"), "bzero": ("TZERO", "TSCAL")}[next(iter(card))]
        for column in 1, 2:
            assert header[f"{cards[0]}{column}"] == next(iter(card.values())) and f"{cards[1]}{column}" not in header
        size = np.dtype({"B": ">u1", "I": ">i2", "J": ">i4", "K": ">i8"}[letter])
        rows = raw.view(np.ndarray).view(np.uint8).reshape(3, -1)[:, : size.itemsize]
        assert np.frombuffer(rows.tobytes(), size).tolist() == [1, 2, 100], dtype


def test_ascii_tables(tmp_path):
    """The fields of an ASCII table are wide enough for every number of a type, and both readers get it back. The error
    for what it cannot have names the column or the type, and leaves no file."""
    path = tmp_path / "a.fits"
    columns, floats = {"t": ["a", "", "bcd", "ef"]}, {}
    for order in "<>":
        for name in ("u1", "i1", "i2", "i4", "i8"):
            most = np.iinfo(name)
            columns[f"{name}{'<>'.index(order)}"] = np.array([most.min, 0, 1, most.max], order + name)
        for name in ("f4", "f8"):
            most = np.finfo(name)
            numbers = np.array([-most.max, np.nan, -most.tiny / 3, 1 / most.dtype.type(3)], order + name)
            columns[f"{name}{'<>'.index(order)}"] = numbers
            floats[f"{name}{'<>'.index(order)}"] = {"null": "NONE"}
    schema = {name: floats.get(name, {}) for name in columns}
    _native.write_table(str(path), columns, schema=schema, ascii=True)
    with fits.open(path) as hdus:
        assert isinstance(hdus[1], fits.TableHDU)
        theirs = {name: np.array(hdus[1].data[name]) for name in columns}
    ours = _native.Table(str(path), 1).read()
    for name, values in columns.items():
        if name == "t":
            assert [text.rstrip() for text in theirs[name].tolist()] == values
            continue
        for found in (theirs[name], np.asarray(ours[name])):
            # The field has the digits of the type, so a wider one has to be rounded to it.
            np.testing.assert_array_equal(found.astype(values.dtype), values, err_msg=name)
    path.unlink()

    for values, wanted, why in wrong_ascii_columns():
        with pytest.raises((RuntimeError, ValueError), match=why):
            _native.write_table(str(path), {"c": values}, schema={"c": wanted}, ascii=True)
        assert os.listdir(tmp_path) == [], why


def test_a_schema_that_fits_no_table(tmp_path):
    """A schema names the columns that there are, and all have the same rows."""
    two, three = np.zeros(2), np.zeros(3)
    wrong = [
        ({"c": two}, {"c": {}, "d": {}}, "Schema column missing data: d"),
        ({"c": two, "d": two}, {"c": {}}, "Schema/data column count mismatch"),
        ({"c": two, "d": three}, None, "Column row count mismatch: 'd' has 3 rows, not 2"),
        ({"c": two, "C": two}, None, "'C'.*another one has the same name, whatever the case of its letters"),
        ({}, None, "a table needs at least one column"),
    ]
    for columns, schema, why in wrong:
        for ascii in (False, True):
            with pytest.raises((RuntimeError, ValueError), match=why):
                _native.write_table(str(tmp_path / "a.fits"), columns, schema=schema, ascii=ascii)
            assert os.listdir(tmp_path) == [], why


def test_values_that_belong_to_no_row(tmp_path):
    path = str(tmp_path / "a.fits")
    values = np.array([10**9, 1, 2, 3, 10**9])
    _native.write_table(path, {"c": Ragged(values, np.array([1, 3, 3, 4]))}, schema={"c": {"format": "PI"}})
    assert [row.tolist() for row in fits.getdata(path)["c"]] == [[1, 2], [], [3]]


def test_texts_without_characters_are_rows(tmp_path):
    path = str(tmp_path / "a.fits")
    for values in (np.zeros((3, 0), "u1"), np.zeros((3, 0)), Fixed(np.zeros((3, 0), "u1")), [None] * 3, [""] * 3):
        for form, is_ascii in (("5A", False), ("A5", True)):
            _native.write_table(path, {"c": values}, schema={"c": {"format": form}}, ascii=is_ascii, replace=True)
            assert [text.strip() for text in fits.getdata(path)["c"]] == [""] * 3


def test_wrong_masks(tmp_path):
    """Only truth values have a mask that says which of them are missing."""
    path = tmp_path / "a.fits"
    truth, mask = np.ones((3, 2), bool), np.zeros((3, 2), bool)
    cases = [
        ({"c": truth}, {"d": mask}, {}, "logical_nulls names column 'd', which the table does not have"),
        ({"c": ["a", "b"]}, {"c": mask}, {}, "column 'c': only truth values have nulls apart from them"),
        ({"c": np.ones((3, 2))}, {"c": mask}, {}, "column 'c': logical values and their nulls are bool, not float64"),
        ({"c": truth}, {"c": np.zeros((3, 2))}, {}, "column 'c': logical values and their nulls are bool, not float64"),
        ({"c": truth}, {"c": mask[:2]}, {}, "column 'c': 4 null flags for 6 values"),
        ({"c": truth}, {"c": mask.T}, {}, "column 'c': the null flags have 2 rows, and the values 3"),
        ({"c": truth}, {"c": mask}, {"c": {"format": "2X"}}, r"column 'c': a bit \(X\) column has no null value"),
        (
            {"c": truth},
            {"c": mask},
            {"c": {"format": "2J"}},
            "bool values do not go into a column with the format '2J'",
        ),
    ]
    for columns, nulls, schema, why in cases:
        with pytest.raises((RuntimeError, ValueError), match=why):
            _native.write_table(str(path), columns, schema=schema or None, logical_nulls=nulls)
        assert not path.exists()


def old_table(path):
    """Three rows of columns with any type. Only `j` has a number for missing values."""
    columns = {
        "j": np.arange(3, dtype="i4"),
        "u": np.arange(3, dtype="u4"),
        "e": np.arange(3, dtype="f4"),
        "v": np.zeros((3, 2)),
        "l": np.ones(3, bool),
        "x": np.ones((3, 9), bool),
        "a": ["ab", "c", "def"],
        "p": [np.arange(size, dtype="i2") for size in (2, 0, 3)],
        "q": [np.frombuffer(text, "u1") for text in (b"abc", b"", b"d")],
    }
    schema = dict.fromkeys(columns, {}) | {"j": {"null": -9}, "x": {"format": "9X"}, "q": {"format": "PA"}}
    _native.write_table(str(path), columns, schema=schema, replace=True)


def wrong_rows():
    """Columns for two new rows, and what the error says about them."""
    two = np.zeros(2, "i4")
    for name in "ux":
        for nothing in (None, [None, None]):
            yield {"j": two, name: nothing}, f"No (undefined value|TNULL) to fill column {name}"
    yield {"j": two, "e": [None]}, "append_rows column length mismatch for e"
    yield {"a": [None], "j": two}, "append_rows column length mismatch for j"
    yield {"z": two}, "Column not found for append_rows: z"
    yield {"j": two, "J": two}, "append_rows: a column has two names here: j"
    yield {"j": two, "e": np.zeros(3, "f4")}, "append_rows column length mismatch for e"
    yield {"j": np.zeros((2, 2), "i4")}, "append_rows repeat mismatch for j: column repeat=1 payload width=2"
    yield {"v": np.zeros((2, 2, 2))}, "append_rows only supports 1D/2D columns for v"
    yield {"x": np.ones((2, 8), bool)}, "append_rows repeat mismatch for x: column repeat=9 payload width=8"
    yield {"e": np.zeros(2, "c8")}, "column 'e': complex64 values do not go into a column with the format '1E'"
    yield {"e": np.zeros(2, "f2")}, "column 'e': float16 values do not go into a column with the format '1E'"
    yield {"l": two}, "column 'l': int32 values do not go into a column with the format '1L'"
    yield {"u": np.array([5, 2**32])}, "The value 4294967296 of row 1 does not go into a column with TFORM = '1J'"
    yield {"e": ["a", "b"]}, "append_rows expects numbers, not texts or arrays of different lengths, for e"
    yield {"a": np.zeros((2, 2))}, "append_rows string ndarray must be uint8 for a"
    yield {"a": np.zeros((2, 2, 2), "u1")}, "append_rows string ndarray must be 1D/2D for a"
    yield {"a": np.full((2, 4), 65, "u1")}, "append_rows string width 4 exceeds column 3 for a"
    yield {"a": Fixed(np.full((2, 4), 65, "u1"))}, "append_rows string width 4 exceeds column 3 for a"
    yield {"a": [two, two]}, "append_rows string column expects list/tuple/str for a"
    yield {"a": ["a", "\n"]}, "column 'a', row 1: .* unexpected byte 10 at index 0"
    yield {"a": ["a", "\udcff"]}, "column 'a', row 1: .* unexpected byte"
    yield {"p": two}, "append_rows VLA column expects list/tuple for p"
    yield {"p": ["a", "b"]}, "append_rows VLA column expects list/tuple for p"
    yield {"q": ["a", "\x07"]}, "column 'q', row 1: .* unexpected byte 7 at index 0"
    yield {"p": [np.zeros(2), np.array([1, 2**20])]}, "The value 1048576 of row 1 does not go into"
    yield {"p": [np.zeros(2, "c8")] * 2}, "column 'p': complex64 values do not go into a column with the format '1PI"
    yield {"q": [np.zeros(1)] * 2}, "column 'q': float64 values do not go into a column with the format 'PA"
    yield {"q": [np.zeros(0, "u1"), np.array([65, 7], "u1")]}, "column 'q', row 1: .* unexpected byte 7 at index 1"
    joined = Ragged(np.array([7, 65, 65, 7, 7], "u1"), np.array([1, 3, 4]))
    yield {"q": joined}, "column 'q', row 1: .* unexpected byte 7 at index 0"


def test_wrong_rows(tmp_path):
    """Whatever is wrong with new rows, the file has the bytes that it had."""
    path = tmp_path / "a.fits"
    old_table(path)
    old = path.read_bytes()
    changes = {
        "append_rows": lambda new: _native.append_rows(str(path), 1, new),
        "insert_rows": lambda new: _native.insert_rows(str(path), 1, 1, new),
        "update_rows": lambda new: _native.update_rows(str(path), 1, 1, new),
        "append_plain": lambda new: _native.append_plain(str(path), 1, new),
    }
    for new, why in wrong_rows():
        for what, change in changes.items():
            if what == "append_plain":
                # Whoever calls this asks another function for everything that is not plain.
                assert change(new) is False, new
            else:
                with pytest.raises((RuntimeError, ValueError), match=why.replace("append_rows", what)):
                    change(new)
            assert path.read_bytes() == old, (what, new)

    row = {"j": np.zeros(1, "i4")}
    places = [
        (lambda: _native.insert_rows(str(path), 1, 4, row), "insert_rows start_row out of range"),
        (lambda: _native.update_rows(str(path), 1, 3, row), "update_rows goes beyond the last of 3 rows"),
        (lambda: _native.delete_rows(str(path), 1, 3, 1), "delete_rows start_row out of range"),
        (lambda: _native.append_rows(str(path), 0, row), "HDU 0 of .*a.fits is not a table"),
        (lambda: _native.append_rows(str(path), 2, row), "Could not move to HDU 2 of .*a.fits"),
        (lambda: _native.rename_columns(str(path), 1, {"z": "a"}), "Column not found for rename_columns: z"),
        (lambda: _native.rename_columns(str(path), 1, {"j": "k", "J": "m"}), "Column renamed more than once: j"),
        (lambda: _native.rename_columns(str(path), 1, {"j": "A"}), "Target column already exists: A"),
        (lambda: _native.rename_columns(str(path), 1, {"j": " "}), "' ' cannot be the name of a column: it is empty"),
        (lambda: _native.rename_columns(str(path), 1, {"j": "k" * 69}), "it has more than 68 characters"),
        (lambda: _native.drop_columns(str(path), 1, ["j", "z"]), "Column not found for drop_columns: z"),
    ]
    for change, why in places:
        with pytest.raises((RuntimeError, ValueError), match=why):
            change()
        assert path.read_bytes() == old, why
    assert _native.append_plain(str(path), 0, row) is False
    assert _native.append_plain(str(path), 2, row) is False


@pytest.mark.parametrize("how", ["append_rows", "insert_rows", "update_rows"])
@pytest.mark.parametrize("nothing", [None, [None, None]])
def test_rows_of_nothing_but_none(tmp_path, how, nothing):
    """When a list like that was the first column, no row was written, and nobody was told."""
    path, nan = tmp_path / "a.fits", np.nan
    where, rows = ((), slice(3, 5)) if how == "append_rows" else ((1,), slice(1, 3))
    # A truth value that nobody knows is the byte 0, at which NumPy ends a text.
    for name, missing in {"a": "", "p": [], "q": [], "e": nan, "v": nan, "l": b"", "j": -9}.items():
        old_table(path)
        assert getattr(_native, how)(str(path), 1, *where, {name: nothing, "u": np.array([7, 8], "u4")})
        table = fits.getdata(path, logical_as_bytes=True)
        assert table["u"][rows].tolist() == [7, 8]
        for cell in table[name][rows]:
            assert np.asarray(cell).tolist() == missing or np.isnan(np.asarray(cell, "f8")).all(), (name, cell)


def test_texts_of_different_lengths(tmp_path):
    """A column with arrays of letters takes texts."""
    path = tmp_path / "a.fits"
    _native.write_table(str(path), {"q": ["abc", None, b"d", ""]}, schema={"q": {"format": "PA"}})
    _native.append_rows(str(path), 1, {"q": ["", "xyz"]})
    _native.update_rows(str(path), 1, 1, {"q": Fixed(np.array([[65, 66], [67, 0]], "u1"))})
    texts = ["".join(cell) for cell in fits.getdata(path)["q"]]
    assert texts == ["abc", "AB", "C", "", "", "xyz"]


def test_a_stream_goes_on_after_wrong_rows(tmp_path):
    path = tmp_path / "a.fits"
    old_table(path)
    _native.drop_columns(str(path), 1, ["p", "q"])
    stream = _native.TableStream(str(path), 1)
    assert stream.num_rows == 3
    wrong = [
        (lambda: stream.write({"j": np.array([1, 2**40])}), "The value 1099511627776 of row 1 does not go into"),
        (
            lambda: stream.write_bytes(np.zeros((2, 5), "u1")),
            f"rows are 5 bytes wide, the table's are {stream.row_bytes}",
        ),
        (lambda: stream.write_bytes(np.zeros((2, stream.row_bytes), "i1")), "C-contiguous 2-D uint8 CPU array"),
        (lambda: stream.write_bytes(np.zeros((4, stream.row_bytes), "u1")[::2]), "C-contiguous 2-D uint8 CPU array"),
        (lambda: stream.write_bytes(np.zeros(stream.row_bytes, "u1")), "C-contiguous 2-D uint8 CPU array"),
    ]
    for number, (work, why) in enumerate(wrong):
        with pytest.raises((RuntimeError, ValueError), match=re.escape(why)):
            work()
        stream.write({"j": np.array([10 + number])})
        assert stream.num_rows == 4 + number
    stream.write_bytes(np.zeros((0, 5), "u1"))
    stream.close()
    stream.close()
    with pytest.raises(RuntimeError, match="the stream is closed"):
        stream.write({"j": np.zeros(2, "i4")})
    assert stream.num_rows == 8
    assert fits.getdata(path)["j"].tolist() == [0, 1, 2, 10, 11, 12, 13, 14]
