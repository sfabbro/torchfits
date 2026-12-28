"""Tables whose cards are odd, against CFITSIO. Whatever `_native` reads there, CFITSIO finds as well.

They need $CFITSIO_TREE, the source of CFITSIO. With TORCHFITS_FILES=5000 they take some seconds. Three things are
different on purpose: a TSCAL or TNULL without any value is as good as none, an infinite number is a number, and a TNULL
that only makes sense after TZERO counts, because torchfits 1.3 wrote such ones.
"""

import ctypes
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from test_tables import any_cells, block
from torchfits import _native

pytestmark = pytest.mark.skipif("CFITSIO_TREE" not in os.environ, reason="CFITSIO_TREE is not set")

FILES = int(os.environ.get("TORCHFITS_FILES", 300))
ODD = {
    "TSCAL": "1|0|2|-1|0.5|1.0|1D0|-3.0|1E-3|2147483648|''|' '".split("|"),
    "TZERO": "0|1|-1|0.5|-128|32768|32768.0|2147483648|9223372036854775808|1D3||''|' '".split("|"),
    "TNULL": "0|1|255|-32768|300|99999999999999999999|''|junk".split("|"),
}
LONG = ctypes.c_longlong


@pytest.fixture(scope="module")
def cfitsio():
    sys.path.append(str(Path(__file__).resolve().parents[2] / "rust" / "compat" / "tests"))
    import reference

    return ctypes.CDLL(str(reference.build()))


class Theirs:
    """The table in the second HDU of a file, as CFITSIO reads it."""

    def __init__(self, library, path):
        self.library, self.file, status = library, ctypes.c_void_p(), ctypes.c_int()
        library.ffdkopn(ctypes.byref(self.file), bytes(path), 0, ctypes.byref(status))
        library.ffmahd(self.file, 2, None, ctypes.byref(status))
        assert status.value == 0

    def close(self):
        self.library.ffcmsg()
        self.library.ffclos(self.file, ctypes.byref(ctypes.c_int()))

    def values(self, column, row, count):
        """So many numbers from the beginning of a row on, and which of them are missing. None if that fails."""
        values, missing, status = np.zeros(count), np.zeros(count, "i1"), ctypes.c_int()
        places = (array.ctypes.data_as(ctypes.c_void_p) for array in (values, missing))
        where = LONG(row + 1), LONG(1), LONG(count)
        self.library.ffgcfd(self.file, column, *where, *places, ctypes.byref(ctypes.c_int()), ctypes.byref(status))
        return None if status.value else (values, missing != 0)

    def length(self, column, row):
        """How many values an array has."""
        count, start, status = LONG(), LONG(), ctypes.c_int()
        self.library.ffgdesll(self.file, column, LONG(row + 1), *map(ctypes.byref, (count, start, status)))
        return count.value


def write(path, row, rows, more, cards, data):
    head = f"XTENSION= 'BINTABLE'|BITPIX  = 8|NAXIS   = 2|NAXIS1  = {row}|NAXIS2  = {rows}|PCOUNT  = {more}|GCOUNT  = 1"
    headers = "SIMPLE  = T|BITPIX  = 8|NAXIS   = 0|END".split("|"), [*head.split("|"), *cards, "END"]
    headers = (block("".join(card.ljust(80) for card in cards).encode(), b" ") for cards in headers)
    path.write_bytes(b"".join(headers) + block(data))


@pytest.mark.filterwarnings("ignore:invalid value encountered in cast")
def test_numbers_of_columns_with_odd_cards(tmp_path, cfitsio):
    path, seen = tmp_path / "a.fits", 0
    for seed in range(FILES):
        random = np.random.default_rng(seed)
        rows, columns = int(random.choice([1, 2, 17, 300])), int(random.integers(1, 6))
        cards, cells = [f"TFIELDS = {columns}"], []
        for i in range(1, columns + 1):
            letter, repeat = str(random.choice(list("BIJKED"))), int(random.choice([1, 1, 2, 9]))
            stored, values = any_cells(random, letter, rows, repeat)
            if letter in "ED":
                # CFITSIO takes the smallest numbers for 0.
                values[abs(values) < np.finfo(values.dtype.newbyteorder("=")).tiny] = 0
            cells.append(stored)
            odd = [f"{key}{i}  = {random.choice(texts)}" for key, texts in ODD.items() if random.random() < 0.4]
            cards += [f"TFORM{i}  = '{repeat}{letter}'", f"TTYPE{i}  = 'C{i}'", *odd]
        data = np.concatenate(cells, axis=1)
        write(path, data.shape[1], rows, 0, cards, data.tobytes())
        made, theirs = _native.Table(str(path)), Theirs(cfitsio, path)
        for i, name in enumerate(made.columns, 1):
            arrow = pa.record_batch(made.read_arrow([name])).column(0)
            arrow = arrow.flatten() if pa.types.is_fixed_size_list(arrow.type) else arrow
            found = np.asarray(made.read([name])[name]).reshape(-1).astype("f8")
            is_missing = np.asarray(arrow.is_null()) | np.isnan(found)
            expected, is_missing_there = theirs.values(i, 0, len(found))
            why = seed, name, [card for card in cards if card[5] == str(i)]
            assert np.array_equal(is_missing, is_missing_there & ~np.isinf(found)), why
            is_number = np.isfinite(found) & ~is_missing
            assert np.allclose(found[is_number], expected[is_number], 1e-6, 0), why
            seen += is_number.any()
        theirs.close()
    assert seen > FILES


def test_arrays_with_an_odd_place_of_the_heap(tmp_path, cfitsio):
    path, read, refused = tmp_path / "a.fits", 0, 0
    for seed in range(FILES):
        random = np.random.default_rng(seed)
        rows, letter, is_long = int(random.choice([1, 3, 20])), str(random.choice(list("BIJ"))), random.random() < 0.5
        places, heap = [], b""
        for count in random.choice([0, 1, 5, 30], rows).tolist():
            heap += bytes(random.choice([0, 0, 3]))
            places.append((count, len(heap)))
            heap += any_cells(random, letter, 1, count)[0].tobytes()
        if random.random() < 0.2:
            wrong = [(5, len(heap)), (1, len(heap) - 1), (-1, 0), (1, -1), (0, 10**6), (10**6, 0), (5, 10**6)]
            places[random.integers(0, rows)] = wrong[random.integers(0, len(wrong))]
        cells = np.array(places, ">i8" if is_long else ">i4").tobytes()
        table, gap = len(cells), int(random.choice([0, 0, 4, 100, 2880, 3000]))
        good = [table + gap] * 6
        place = int(random.choice([*good, 0, table, table + gap + 1, 10**7, -5, table - 1]))
        cards = ["TFIELDS = 1", f"TFORM1  = '1{'Q' if is_long else 'P'}{letter}(30)'", f"THEAP   = {place}"]
        more = gap + len(heap)
        more = int(random.choice([more, more, more, len(heap), max(0, more - 3)]))
        write(path, table // rows, rows, more, cards, cells + bytes(gap) + heap)
        made, theirs = _native.Table(str(path)), Theirs(cfitsio, path)
        for row in range(rows):
            try:
                found = np.asarray(made.read(rows=[row])["COL1"][0])
            except RuntimeError as error:
                assert "Invalid VLA geometry" in str(error)
                refused += 1
                continue
            assert len(found) == theirs.length(1, row), (seed, row)
            if len(found):
                assert np.array_equal(found, theirs.values(1, row, len(found))[0]), (seed, row)
                read += 1
        theirs.close()
    assert read > FILES and refused > FILES // 2, (read, refused)
