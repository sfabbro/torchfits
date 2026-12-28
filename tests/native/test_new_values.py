"""Values that go into a file. A reader finds what was given, or there is an error, and then the file is as it was."""

import math
import os
from fractions import Fraction

import fitsio
import numpy as np
import pytest
from astropy.io import fits
from numpy.lib.stride_tricks import sliding_window_view

from torchfits import _native

TYPES = ["u1", "i1", "u2", "i2", "u4", "i4", "u8", "i8", "f4", "f8", ">i2", ">u8", ">f4", ">f8"]
WHOLE = {0, 1, 2, 14, 1000, 2**53 + 1}
WHOLE |= {sign * (2**bits + more) for bits in (7, 8, 15, 16, 31, 32, 63, 64) for sign in (-1, 1) for more in (-1, 0, 1)}
REAL = [0.5, 1.5, 2.5, -0.5, 0.1, -32.0, 77.0, 127.5, 65535.4, 2.0**63 - 1024, 2.0**64 - 2048, 65504.0]
REAL += [3.4e38, 3.5e38, -3.5e38, 1e300, 1e-300, math.nan, math.inf, -math.inf]
# The types that a file has, and what is added to the numbers when they stand for a type that FITS has not.
STORED = {"u1": -128, ">i2": 2**15, ">i4": 2**31, ">i8": 2**63, ">f4": None, ">f8": None}
BITPIX = {8: "u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}
TFORM = {"B": "u1", "I": ">i2", "J": ">i4", "K": ">i8", "E": ">f4", "D": ">f8"}


def meanings_of(stored):
    """The scale, the zero and the number for a missing value that an image or a column can have."""
    integers = [(1, STORED[stored], None), (1, 0, 77), (1, 5, None), (1, -(2**40), None), (0.5, 10, 77)]
    return [(1, 0, None), (2, -7.25, None), (1e-30, 0, None)] + (integers if STORED[stored] else [])


def values_of(dtype):
    """Values that numbers of this type have exactly, among them the first and the last one."""
    dtype = np.dtype(dtype)
    if dtype.kind == "b":
        return [False, True]
    if dtype.kind in "iu":
        return sorted(value for value in WHOLE if np.iinfo(dtype).min <= value <= np.iinfo(dtype).max)
    values = [*REAL, *map(float, sorted(WHOLE)), float(np.finfo(dtype).max)]
    return [value for value in values if value != value or float(dtype.type(value)) == value]


def in_image(value, stored, scale, zero, missing):
    """The number that stands for a value in the file, or None if there is none."""
    is_plain = (scale, zero) == (1, 0)
    if stored[1] == "f":
        number = np.array([value if is_plain else (float(value) - zero) / scale]).astype(stored)[0].item()
        return number if math.isfinite(number) or not math.isfinite(value) else None
    if value != value:
        return missing
    number = value if scale == 1 else (float(value) - zero) / scale
    if math.isinf(number):
        return None
    # Without a scale, every digit counts.
    number = round(number) - (zero if scale == 1 else 0)
    limits = np.iinfo(stored)
    # What reads as NaN is not the number that was given. Integers have no other way to say that a pixel has no value.
    is_hidden = isinstance(value, float) and number == missing
    return number if limits.min <= number <= limits.max and not is_hidden else None


def in_column(value, stored, scale, zero, missing):
    """The same for a table. There, floats become integers as in CFITSIO, which rounds only what is scaled."""
    if stored[1] == "f" or not math.isfinite(value) or (scale == 1 and isinstance(value, int)):
        return in_image(value, stored, scale, zero, missing)
    is_cut = scale == 1 and zero in (0, 2**63)
    number = Fraction(value) - zero if is_cut else (float(value) - zero) / scale
    limits = np.iinfo(stored)
    if not math.isfinite(number) or not limits.min - Fraction(49, 100) <= number <= limits.max + Fraction(49, 100):
        return None
    return math.trunc(value) - zero if is_cut else math.trunc(number + math.copysign(0.5, number))


def meaning_of(number, scale, zero, missing):
    """The value that a number in the file stands for."""
    if number == missing or not math.isfinite(number):
        return math.nan if number == missing else number
    return float(Fraction(number) * Fraction(scale) + Fraction(zero))


def write_all(path, stored, meaning, dtype, in_file, write, error):
    """Try all values that a type has, and write those that the file can have. Their numbers are returned."""
    wanted = [(value, in_file(value, stored, *meaning)) for value in values_of(dtype)]
    before = path.read_bytes()
    for value in [value for value, number in wanted if number is None]:
        with pytest.raises(error):
            write(np.array([value], dtype))
            pytest.fail(f"{value} went into {stored} with {meaning}")
    assert path.read_bytes() == before
    write(np.array([value for value, number in wanted if number is not None], dtype))
    return [number for _, number in wanted if number is not None]


def check(found, numbers, meaning, which):
    """Whether somebody has read the values that the numbers mean. Among integers, a missing one is its number."""
    found, (scale, zero, missing) = np.asarray(found), meaning
    is_real = found.dtype.kind == "f"
    means = np.array([meaning_of(number, scale, zero, missing if is_real else None) for number in numbers])
    means = means.astype(found.dtype) if is_real else means
    assert np.allclose(found.astype("f8"), means, 1e-6, 1e-6, equal_nan=True), which


@pytest.mark.filterwarnings("ignore:overflow")
@pytest.mark.parametrize("bitpix", BITPIX)
def test_pixels(tmp_path, bitpix):
    path, stored = tmp_path / "a.fits", BITPIX[bitpix]

    def write(values):
        _native.write_box(str(path), 0, [0, 0], values.reshape(1, -1))

    for meaning in meanings_of(stored):
        cards = {name: value for name, value in zip(("BSCALE", "BZERO", "BLANK"), meaning) if value is not None}
        _native.write_file(str(path), [{"data": np.zeros((1, 80), stored), "header": cards}], replace=True)
        for dtype in ["?", "f2", *TYPES]:
            numbers = write_all(path, stored, meaning, dtype, in_image, write, ValueError)
            found = np.fromfile(path, stored, len(numbers), offset=2880)
            assert np.array_equal(found, np.array(numbers, stored), equal_nan=bitpix < 0), (dtype, meaning)
            for pixels in (_native.read_image(str(path), 0), fits.getdata(path)):
                check(pixels[0, : len(numbers)], numbers, meaning, (dtype, meaning))


@pytest.mark.filterwarnings("ignore:overflow")
@pytest.mark.parametrize("form", TFORM)
def test_cells(tmp_path, form):
    path, stored = tmp_path / "a.fits", TFORM[form]

    def write(values):
        _native.append_rows(str(path), 1, {"c": values})

    for meaning in meanings_of(stored):
        schema = {name: value for name, value in zip(("bscale", "bzero", "null"), meaning) if value is not None}
        empty = {"c": np.zeros(0, np.dtype(stored).newbyteorder("="))}
        _native.write_table(str(path), empty, schema={"c": schema | {"format": form}}, replace=True)
        numbers = []
        for dtype in TYPES:
            numbers += write_all(path, stored, meaning, dtype, in_column, write, RuntimeError)
        found = np.fromfile(path, stored, len(numbers), offset=5760)
        assert np.array_equal(found, np.array(numbers, stored), equal_nan=form in "ED"), meaning
        check(_native.Table(str(path), 1).read()["c"], numbers, meaning, meaning)
        if meaning[:2] in ((1, 0), (1, STORED[stored])) and meaning[2] is None:
            check(fits.getdata(path, 1)["c"], numbers, meaning, meaning)


# The letters of CFITSIO for all types. FITS itself has no S, U, V and W, so that a file gets other ones with a TZERO.
LETTERS = {"?": "L", "u1": "B", "i1": "S", "u2": "U", "i2": "I", "u4": "V", "i4": "J", "u8": "W", "i8": "K"}
LETTERS |= {"f4": "E", "f8": "D", "c8": "C", "c16": "M"}
# How many numbers a row has: one, some, or another number in each row.
SHAPES = {
    "{}": lambda values: values,
    "3{}": lambda values: np.resize(values, (len(values), 3)),
    "1P{}": lambda values: [np.roll(values, row)[: row % 5] for row in range(len(values))],
}


def all_of(dtype):
    """An array with the values for a type. A complex number has two that follow each other."""
    part = {"c8": "f4", "c16": "f8"}.get(dtype)
    if part is None:
        return np.array(values_of(dtype), dtype)
    return sliding_window_view(np.array(values_of(part), part), 2).copy().view(dtype)[:, 0]


@pytest.mark.filterwarnings("ignore:overflow")
@pytest.mark.parametrize("shape", SHAPES)
def test_new_columns(tmp_path, shape):
    path = tmp_path / "a.fits"
    for dtype, letter in LETTERS.items():
        given = SHAPES[shape](all_of(dtype))
        for schema in (None, {"c": {"format": shape.format(letter)}}):
            _native.write_table(str(path), {"c": given}, schema=schema, replace=True)
            found = _native.Table(str(path), 1).read()["c"]
            if isinstance(found, tuple):
                found = [found[0][start:end] for start, end in zip(found[1][:-1], found[1][1:])]
            assert {np.asarray(row).dtype for row in found} == {np.dtype(dtype)}
            all_found = [found]
            # Neither of the others adds TZERO to arrays.
            if "P" not in shape or letter not in "SUVW":
                all_found += [fits.getdata(path, 1)["c"], fitsio.read(path, vstorage="object")["c"]]
            for found in all_found:
                assert len(found) == len(given)
                assert all(np.array_equal(*rows, equal_nan=dtype != "?") for rows in zip(found, given)), dtype


class Fixed:
    """Texts of the same size, whose bytes are the rows of an array."""

    def __init__(self, rows):
        self._fits_fixed_bytes = rows

    def __getitem__(self, rows):
        return Fixed(self._fits_fixed_bytes[rows])


# What a column cannot have: its keywords, and the values of three rows. The last one is wrong, as the error says.
WRONG = [
    ({"format": "E"}, np.array([1, 2, 1e300]), "1e300 of row 2"),
    ({"format": "2E"}, np.array([[1, 2], [3, 4], [5, -1e39]]), "-1e39 of row 2"),
    ({"format": "1PE"}, [np.zeros(9), np.zeros(0), np.array([1, 1e300])], "1e300 of row 2"),
    ({"format": "C"}, np.array([1, 2, 1e300j]), "1e300 of row 2"),
    ({"format": "I"}, np.array([1, 2, 32768]), "32768 of row 2"),
    ({"format": "B"}, np.array([1, 2, -1], "i1"), "-1 of row 2"),
    ({"format": "S"}, np.array([1, 2, 128]), "128 of row 2"),
    ({"format": "W"}, np.array([1, 2, -1]), "-1 of row 2"),
    ({"format": "J"}, np.array([1, 2, math.nan]), "NaN of row 2 .* and no valid TNULL"),
    ({"format": "1PJ"}, [np.zeros(9), np.zeros(0), np.array([1, math.nan])], "NaN of row 2"),
    ({"format": "5A"}, ["a", "b", "a\nb"], "'c', row 2: .* byte 10 at index 1"),
    ({"format": "5A"}, ["a", "b", "a\0b"], "'c', row 2: .* byte 0 at index 1"),
    ({"format": "5A"}, [b"a", b"b", b"abc\xff"], "'c', row 2: .* byte 255 at index 3"),
    ({"format": "2A"}, Fixed(np.array([[65, 0], [66, 67], [68, 9]], "u1")), "'c', row 2: .* byte 9 at index 1"),
    (
        {"format": "1PA"},
        [np.array(row, "u1") for row in ([65, 66, 0], [], [65, 10])],
        "'c', row 2: .* byte 10 at index 1",
    ),
    ({"format": "1QA"}, [np.array(row, "u1") for row in ([65], [], [66, 0, 65])], "'c', row 2: .* byte 0 at index 1"),
]
WRONG_IN_ASCII = [
    ({"format": "I3"}, np.array([1, 2, -100]), "-100 of row 2"),
    ({"format": "F5.2"}, np.array([1, 2, 1e5]), "100000.0 of row 2"),
    ({"format": "E12.4"}, np.array([1, 2, math.nan]), "'c' has null values"),
    ({"format": "E12.4"}, np.array([1, 2, math.inf]), "cannot store infinite values"),
    ({"format": "A5"}, ["a", "b", "a\nb"], "'c', row 2: .* byte 10 at index 1"),
]


@pytest.mark.parametrize("is_ascii", [False, True])
def test_wrong_values(tmp_path, is_ascii):
    path = tmp_path / "a.fits"
    for schema, given, error in WRONG_IN_ASCII if is_ascii else WRONG:
        options = {"schema": {"c": schema}, "ascii": is_ascii, "replace": True}
        with pytest.raises((RuntimeError, ValueError), match=error):
            _native.write_table(str(path), {"c": given}, **options)
        assert os.listdir(tmp_path) == []
        # The other rows are right.
        _native.write_table(str(path), {"c": given[:2]}, **options)
        before = path.read_bytes()
        writes = [
            lambda values: _native.append_rows(str(path), 1, {"c": values}),
            lambda values: _native.insert_rows(str(path), 1, 1, {"c": values}),
        ]
        # A stream gets the numbers as the file has them, without the offset of these types.
        if schema["format"] not in "SW":
            writes.append(lambda values: _native.TableStream(str(path), 1).write({"c": values}))
        for write in writes:
            with pytest.raises((RuntimeError, ValueError), match=error):
                write(given)
            assert path.read_bytes() == before
        with pytest.raises((RuntimeError, ValueError), match=error.replace("row 2", "row 0")):
            _native.update_rows(str(path), 1, 1, {"c": given[2:]})
        assert path.read_bytes() == before
        path.unlink()


def test_one_wrong_value_among_many(tmp_path):
    path, count = tmp_path / "a.fits", 5000
    cases = [("f8", "J", math.nan), ("f8", "J", 2.0**31), ("f4", "I", -32769), ("f8", "E", 1e300)]
    cases += [("i8", "J", -(2**31) - 1), ("u8", "K", 2**63), ("i2", "B", 256), ("i1", "B", -1)]
    for dtype, form, wrong in cases:
        # The processor cannot read all numbers where these are.
        size = np.dtype(dtype).itemsize
        given = np.zeros(1 + count * size, "u1")[1:].view(dtype)
        given[:] = np.arange(count) % 100
        _native.write_table(str(path), {"c": given}, schema={"c": {"format": form}}, replace=True)
        assert np.array_equal(fits.getdata(path, 1)["c"], given)
        before = path.read_bytes()
        for row in (0, 13, 4095, 4096, count - 1):
            right, given[row] = given[row], wrong
            with pytest.raises(RuntimeError, match=f" of row {row} does not go into .* TFORM = '{form}'"):
                _native.append_rows(str(path), 1, {"c": given})
            given[row] = right
        assert path.read_bytes() == before


def test_a_missing_value_is_the_number_of_its_column(tmp_path):
    path, nan = str(tmp_path / "a.fits"), math.nan
    given = {
        "B": np.array([nan, 1]),
        "3I": np.array([[1, nan, nan], [nan, 3, 4]]),
        "J": np.array([2, nan], ">f4"),
        "1PK": [np.array([nan, 5]), np.array([nan])],
        "D": np.array([nan, 6]),
    }
    schema = {name: {"format": name} | ({} if name == "D" else {"null": 99}) for name in given}
    wanted = {name: [np.nan_to_num(row, nan=99 if name != "D" else nan) for row in given[name]] for name in given}
    _native.write_table(path, given, schema=schema)
    _native.append_rows(path, 1, given)
    _native.append_rows(path, 1, dict.fromkeys(["B", "3I", "J"]) | {name: given[name][:1] for name in ("1PK", "D")})
    table = fits.getdata(path, 1)
    for name, rows in wanted.items():
        rows += rows + [np.full_like(rows[0], 99) if name in ("B", "3I", "J") else rows[0]]
        assert all(np.array_equal(*pair, equal_nan=True) for pair in zip(table[name], rows, strict=True)), name


def test_a_number_that_the_column_cannot_have_stands_for_no_missing_value(tmp_path):
    path, one = tmp_path / "a.fits", {"c": np.array([1])}
    for form, stored, null in [("B", "B", -1), ("I", "I", 99999), ("J", "J", 2**31), ("S", "B", -1), ("U", "I", 65535)]:
        with pytest.raises(ValueError, match=f"'c': TNULL1 = {null} is no number of its format '{stored}'"):
            _native.write_table(str(path), one, schema={"c": {"format": form, "null": null}})
        assert os.listdir(tmp_path) == []

    # In the file of another program.
    _native.write_table(str(path), one, schema={"c": {"format": "I"}})
    _native.write_cards(str(path), 1, [("TNULL1", 99999, "")])
    before = path.read_bytes()
    with pytest.raises(ValueError, match="'c' .* TNULL1 = 99999 is no number of its format 'I'"):
        _native.append_rows(str(path), 1, {"c": None})
    with pytest.raises(RuntimeError, match="NaN of row 0 .* and no valid TNULL"):
        _native.append_rows(str(path), 1, {"c": np.array([math.nan])})
    assert path.read_bytes() == before
