"""Long random stories with a file, next to a model of what it should hold. HDUs come, and rows, columns, cards and
pixels change. After each step, everybody who can read the file finds what the model has, and no other byte has changed.

A story is a list of steps. What a step does follows from its own seed and from what the file has then, so any step can
be left out. When a story fails, the error has the calls that still fail when no other one can be left out.

    TORCHFITS_STORIES=5000 pytest tests/native/test_stories.py          # so many stories
    TORCHFITS_STORIES=70:71 pytest tests/native/test_stories.py         # those with these seeds
"""

import contextlib
import copy
import dataclasses
import hashlib
import itertools
import json
import math
import os
import re
import subprocess
import sys
import threading
import warnings

import numpy as np
import pytest

import torchfits
from torchfits import _native

pytest.importorskip("torch")
pa = pytest.importorskip("pyarrow")
fitsio = pytest.importorskip("fitsio")
fits = pytest.importorskip("astropy.io.fits")

from test_tables import SHIFTS, meaning, same

FIRST, _, LAST = os.environ.get("TORCHFITS_STORIES", "12").rpartition(":")
SEEDS = range(int(FIRST or 0), int(LAST))
STEPS = 25
# The most rows that a step can write. When a story fails, the shortest one has as few of them as possible.
MOST = 60

NUMBERS = {"B": "u1", "I": "i2", "J": "i4", "K": "i8", "E": "f4", "D": "f8", "C": "c8", "M": "c16"}
# CFITSIO has these letters for numbers with an offset. FITS has not.
WITH_OFFSET = {"B": "S", "I": "U", "J": "V", "K": "W"}
FORMS = "1L 1B 1I 1J 1K 1E 1D 1C 1M 8A 1A 1X 3I 5E 2L 7B 2M 11X 3K 40E".split()
FORMS += "1PL 1PB 1PI 1PJ 1PK 1PE 1PD 1PC 1PM 1PX 1PA 1QJ 1QD".split()
# What other programs write as well.
ODD_FORMS = [*FORMS, *"0J 0A 0PJ 0E 0QD 12A4 0L".split()]
ASCII_FORMS = "I6 I11 F10.3 E16.8 E24.16 D25.16 A8 A1".split()
DIMENSIONS = {"40E": "(8,5)", "3K": "(3,1)", "2M": "(1,2)", "7B": "(7)"}
SCALES = [{}, {}, {}, {"TSCAL": 0.5}, {"TSCAL": 2.0, "TZERO": -8.0}, {"TZERO": 5.0, "TSCAL": 1.0}]
TEXTS = ["", "short", "it's", "''", "a & b &", "long " * 30 + "end", "x" * 68, "'" * 40, "T", "1.5", "a / b"]
VALUES = [*TEXTS, 0, -7, 2**62, 10**25, 0.1, -1e300, 5e-324, True, False, None, 1.5 - 2j]
KEYS = ["NOTE", "EXPTIME", "ESO DET ID", "KEY-1", "KEY_2", "A.B", "ESO INS LONG NAME OF IT", "FILTER", "EXTVER"]
NOTES = ["HISTORY", "COMMENT", ""]
CODECS = ["RICE_1", "GZIP_1", "GZIP_2", "HCOMPRESS_1", "PLIO_1", "BZIP2_1"]
OF_LAYOUT = re.compile(
    "SIMPLE|XTENSION|BITPIX|NAXIS[0-9]*|EXTEND|[PG]COUNT|TFIELDS|THEAP|(TTYPE|TFORM|TBCOL)[0-9]+|DATASUM|CHECKSUM|"
    "LONGSTRN|Z.*|BSCALE|BZERO|BLANK|EXTNAME"
)
# The comments that CFITSIO puts into the first header of a file.
OF_CFITSIO = ("  FITS (Flexible Image", "  and Astrophysics', volume")
ERRORS = (ValueError, RuntimeError, OSError, TypeError)


# ---- the model ----


@dataclasses.dataclass
class Column:
    name: str
    form: str
    cards: dict
    """What the numbers mean, such as TNULL."""
    cells: object = None
    """The numbers of the file, not scaled. It is an array with a row for each one, or a list of arrays."""

    def __post_init__(self):
        self.repeat, self.kind, self.letter = re.match(r"(\d*)([PQ]?)([A-Z])", self.form).groups()
        self.is_ascii = not self.repeat
        self.repeat = int(re.search(r"\d+", self.form)[0]) if self.form[0] == "A" else int(self.repeat or 1)

    @property
    def is_text(self):
        return self.letter == "A" and not self.kind

    def draw(self, rng, count):
        """Numbers for so many rows, as the file has them."""
        if self.kind:
            sizes = [0] * count if self.repeat == 0 else rng.choice([0, 0, 1, 2, 3, 8, 9, 40], count).tolist()
            return [self._draw(rng, (size,)) for size in sizes]
        cells = self._draw(rng, (count, self.repeat))
        if self.is_text:
            ends = rng.integers(0, self.repeat + 1, (count, 1))
            cells[np.arange(self.repeat) >= ends] = 32
        return cells

    def _draw(self, rng, shape):
        letter, size = self.letter, int(np.prod(shape))
        is_plain = self.cards.get("TSCAL", 1) == 1 and self.cards.get("TZERO", 0) in (0, SHIFTS.get(letter))
        if letter in "ALX":
            # Nobody can write an array in which a truth value is missing.
            some = {"A": b"abc '&09", "L": b"TF" if self.kind else b"TF\0", "X": b"\0\1"}[letter]
            return rng.choice(np.frombuffer(some, "u1"), shape).astype(bool if letter == "X" else "u1")
        if self.is_ascii or letter in "EDCM":
            numbers = rng.integers(-7999, 8000, (2, size)) / 8
            if self.is_ascii:
                return (np.trunc(numbers[0]) if letter == "I" else numbers[0]).reshape(shape)
            if is_plain:
                numbers *= 10.0 ** rng.integers(-30, 30, (2, size))
                is_odd = rng.random((2, size)) < 0.1
                numbers[is_odd] = rng.choice([np.nan, np.inf, -np.inf, -0.0], is_odd.sum())
            made = numbers[0] if letter in "ED" else numbers.T.copy().view("c16")
            return made.astype(NUMBERS[letter]).reshape(shape)
        limits = np.iinfo(NUMBERS[letter])
        least, most = (limits.min, limits.max) if is_plain else (max(limits.min, -999), min(limits.max, 999))
        numbers = rng.integers(least, most, shape, NUMBERS[letter], endpoint=True)
        ends = [least, most, self.cards.get("TNULL", 0)]
        return np.where(rng.random(shape) < 0.2, rng.choice(np.array(ends, numbers.dtype), shape), numbers)

    def mean(self, cells):
        """The values that some of the numbers stand for, and which are missing."""
        if self.letter in "AX" or self.is_ascii:
            return cells, np.zeros(cells.shape, bool)
        if self.letter == "L":
            return cells == ord("T"), np.zeros(cells.shape, bool)  # A missing one is false for all who read it.
        return meaning(self.letter, cells, self.cards)

    def values(self, rows):
        """What a reader finds in some rows."""
        if self.kind:
            arrays = [self.cells[row] for row in rows]
            values = self.mean(np.concatenate(arrays))[0] if arrays else []
            return np.split(values, np.cumsum([len(array) for array in arrays[:-1]], dtype=int)) if arrays else []
        values = self.mean(self.cells[rows])[0]
        return values[:, 0] if self.repeat == 1 and not self.is_text or self.is_ascii and not self.is_text else values

    def given(self, rng, cells, are_stored):
        """The same as somebody has them who writes them, and which are missing if they are truth values."""
        if self.letter in "AX" or self.is_ascii or are_stored:
            values, missing = (cells == ord("T"), cells == 0) if self.letter == "L" else (cells, None)
        elif self.kind:
            values, missing = [self.mean(array)[0] for array in cells], None
        else:
            values, missing = self.mean(cells)[0], cells == 0
        if self.kind:
            if self.letter == "L":
                values = [array == ord("T") for array in cells]
            if rng.integers(2) or not cells:
                return values, None
            starts = np.cumsum([0, *map(len, values)])
            return Ragged(np.concatenate(values), starts), None
        if self.is_text:
            texts = [row.tobytes().rstrip().decode() for row in values]
            bytes_ = np.where(np.cumsum(values[:, ::-1] != 32, 1)[:, ::-1] > 0, values, 0).astype("u1")
            ways = [texts, [text.encode() for text in texts], Fixed(bytes_)]
            return ways[rng.integers(3)] if texts else texts, None
        if self.letter in "BIJK" and rng.integers(3) == 0 and abs(values.astype("f8")).max(initial=0) < 2**50:
            values = values.astype(rng.choice(["f8", ">f8"]))
        elif values.dtype.kind in "iufc" and rng.integers(4) == 0:
            values = values.astype(values.dtype.newbyteorder())
        values = values[:, 0] if self.repeat == 1 or self.is_ascii else values
        if self.letter == "L" and missing.any():
            return values, missing.reshape(values.shape)
        return values, None


class Fixed:
    """Texts of the same size, whose bytes are the rows of an array."""

    def __init__(self, rows):
        self._fits_fixed_bytes = rows

    def __repr__(self):
        return f"Fixed({source(self._fits_fixed_bytes)})"


class Ragged:
    """The arrays of all rows in one, and where each of them begins and the last one ends."""

    def __init__(self, values, starts):
        self._fits_ragged = values, starts

    def __repr__(self):
        return "Ragged({}, {})".format(*map(source, self._fits_ragged))


class Hdu:
    """Cards of the caller, as [key, value, comment], and whether there are checksums."""

    def __init__(self, cards=(), has_sums=False):
        self.cards, self.has_sums = [], has_sums
        self.set_cards(cards)

    def place(self, key):
        return next((i for i, card in enumerate(self.cards) if card[0] == key), None)

    def set_cards(self, cards):
        for key, value, comment in cards:
            place = None if key in NOTES else self.place(key)
            if key in NOTES:
                self.cards += [[key, value[at : at + 72].rstrip(), ""] for at in range(0, max(len(value), 1), 72)]
            elif place is None:
                self.cards.append([key, value, comment])
            else:
                self.cards[place][1:] = value, comment or self.cards[place][2]

    @property
    def name(self):
        place = self.place("EXTNAME")
        return None if place is None else self.cards[place][1]


class Table(Hdu):
    def __init__(self, columns, count, is_ascii=False, **about):
        super().__init__(**about)
        self.columns, self.count, self.is_ascii = columns, count, is_ascii
        self.gap = 0  # the bytes between the rows and the heap

    def names(self):
        return [column.name for column in self.columns]

    def replace(self, first, count, new):
        """Put rows in the place of so many others, for all columns or for those of an update."""
        for column in self.columns:
            if column.name in new:
                old, more = column.cells, new[column.name]
                parts = old[:first], more, old[first + count :]
                column.cells = sum(parts, []) if column.kind else np.concatenate(parts)
        self.count += -count + len(next(iter(new.values()), []))


class Image(Hdu):
    def __init__(self, pixels, meaning=(1, 0, None), codec=None, **about):
        super().__init__(**about)
        self.pixels, self.meaning, self.codec = pixels, meaning, codec

    def values(self):
        """What a reader finds."""
        scale, zero, blank = self.meaning
        pixels = self.pixels
        if (scale, zero) == (1, 0) and blank is None or pixels is None:
            return pixels
        shifts = {"u1": ("i1", -128), "i2": ("u2", 2**15), "i4": ("u4", 2**31), "i8": ("u8", 2**63)}
        shift = shifts.get(pixels.dtype.str[1:], (None, None))
        if scale == 1 and zero == shift[1] and blank is None:
            return (pixels.astype("O") + zero).astype(shift[0])
        values = pixels.astype("f8") * scale + zero
        return np.where(pixels == blank, np.nan, values) if blank is not None else values


# ---- calls that can be pasted into a test ----


def bytes_of(cards):
    """The bytes of a header."""
    return "".join(f"{card:80}" for card in [*cards, "END"]).ljust(-(-(len(cards) + 1) // 36) * 2880).encode()


def source(value):
    """Python for a value. `np`, `nan`, `inf` and `path` are there for it."""
    if isinstance(value, np.ndarray):
        kind = value.dtype.str if value.dtype.byteorder == ">" else value.dtype.name
        if value.size == 0:
            return f"np.zeros({value.shape}, {kind!r})"
        if value.dtype.kind == "c":
            return f"np.array({value.view(value.real.dtype).tolist()}, {value.real.dtype.name!r}).view({kind!r})"
        return f"np.array({value.tolist()}, {kind!r})"
    if isinstance(value, bytes) and len(value) > 200:
        cards = [value[at : at + 80].decode("latin-1").rstrip() for at in range(0, len(value), 80)]
        end = cards.index("END") if "END" in cards else 0
        data = value[-(-(end + 1) // 36) * 2880 :] if end else value
        text = f"{data.rstrip(data[-1:])!r}.ljust({len(data)}, {data[-1:]!r})" if data else "b''"
        return f"bytes_of({cards[:end]}) + {text}" if end else text
    if isinstance(value, dict):
        return "{" + ", ".join(f"{key!r}: {source(item)}" for key, item in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        inner = ", ".join(map(source, value)) + "," * (isinstance(value, tuple) and len(value) == 1)
        return f"({inner})" if isinstance(value, tuple) else f"[{inner}]"
    if isinstance(value, np.generic):
        return repr(value.item())
    return repr(value)


class Story:
    def __init__(self, folder, most):
        self.folder, self.path, self.most = folder, str(folder / "a.fits"), most
        self.hdus, self.calls, self.held = [], [], []
        self.changed = set()  # the numbers of the HDUs that a step may change
        self.rng = None

    def call(self, name, *args, **options):
        """Call a function of `_native`, or a method of an object, and write that down."""
        name, function = (f"_native.{name}", getattr(_native, name)) if isinstance(name, str) else name
        self.calls.append(lambda: self.text_of(name, args, options))
        done = function(*args, **options)
        if options.get("atomic") and done is not False:
            # Who has the file open goes on to see what it had, because another one has its name now.
            before = copy.deepcopy(self.hdus)
            for held in self.held:
                held[-1] = before if held[-1] is self.hdus else held[-1]
        return done

    def text_of(self, name, args, options):
        """A call as somebody would write it. This takes long, so only an error asks for it."""
        texts = [*map(source, args), *(f"{key}={source(value)}" for key, value in options.items())]
        call = f"{name}({', '.join(texts)})"
        return re.sub(f"'{re.escape(self.path)}([.a-z]*)'", lambda name: name_of(name[1]), call)

    def chance(self, part=0.5):
        return bool(self.rng.random() < part)

    def pick(self, some):
        some = list(some)
        return some[self.rng.integers(len(some))]

    def any_of(self, kind):
        """The number of some HDU of this kind, and the HDU, or two times None."""
        found = [(i, hdu) for i, hdu in enumerate(self.hdus) if isinstance(hdu, kind)]
        number, hdu = self.pick(found) if found else (None, None)
        self.changed.add(number)
        return number, hdu

    def how(self):
        """Whether a change happens in a copy, which takes the place of the file."""
        return {"atomic": True} if self.chance(0.3) else {}

    # ---- what new HDUs have ----

    def new_cards(self, most=6, with_name=True):
        cards = []
        for _ in range(self.rng.integers(most + 1)):
            key = self.pick([*KEYS, *NOTES, *["EXTNAME"] * with_name])
            if key in NOTES:
                cards.append((key, self.pick(TEXTS[1:]) if key == "" else self.pick(TEXTS), ""))
            elif key == "EXTNAME":
                cards.append((key, self.pick(["SCI", "ERR", "Table", "sci "]).strip(), ""))
            elif key not in [card[0] for card in cards]:
                value = int(self.rng.integers(1, 9)) if key == "EXTVER" else self.pick(VALUES)
                cards.append((key, value, self.pick(["", "a comment", "[s] unit"])))
        return cards

    def new_column(self, name, forms):
        form, cards = self.pick(forms), {}
        letter = form.rstrip("0123456789.")[-1]
        if forms is not ASCII_FORMS and letter in NUMBERS:
            cards = dict(self.pick(SCALES))
            if letter in SHIFTS and self.chance(0.3):
                cards = {"TZERO": int(SHIFTS[letter]), "TSCAL": 1}
            if letter in SHIFTS and self.chance(0.3):
                cards["TNULL"] = self.pick([0, 5, int(np.iinfo(NUMBERS[letter]).max)])
        if self.chance(0.2):
            cards["TUNIT"] = self.pick(["m/s", "Jy", "a long unit " * 7 + "end"])
        if form in DIMENSIONS and self.chance():
            cards["TDIM"] = DIMENSIONS[form]
        return Column(name, form, cards)

    def new_table(self, forms, count=None):
        count = self.pick([0, 1, 2, self.most // 8, self.most]) if count is None else count
        names = [self.pick(["A", "b", "Flux", "X Y", "N-1"]) + str(i) for i in range(self.rng.integers(1, 7))]
        columns = [self.new_column(name, forms) for name in names]
        for column in columns:
            column.cells = column.draw(self.rng, count)
        return Table(columns, count, forms is ASCII_FORMS)

    def as_arguments(self, table):
        """The columns of a new table, their schema, and the truth values that are missing."""
        columns, schema, nulls = {}, {}, {}
        for column in table.columns:
            letter, cards = column.letter, {name[1:].lower(): value for name, value in column.cards.items()}
            has_offset = column.cards.get("TZERO") == SHIFTS.get(letter, 0) and self.chance()
            if has_offset:
                form = column.form.replace(letter, WITH_OFFSET[letter])
                cards = {name: value for name, value in cards.items() if name not in ("scal", "zero")}
            else:
                form = column.form
            values, missing = column.given(self.rng, column.cells, not has_offset)
            columns[column.name] = values
            if missing is not None:
                nulls[column.name] = missing
            names = {"scal": "bscale", "zero": "bzero"}
            schema[column.name] = {"format": form} | {names.get(name, name): value for name, value in cards.items()}
        return columns, schema, nulls or None

    def new_image(self, codec):
        rng = self.rng
        kinds = ["u1", "i2", "i4", "i8", "f4", "f8", "i1", "u2", "u4", "u8"]
        kind = np.dtype(self.pick(kinds if codec is None else ["u1", "i2", "i4", "u2"]))
        sides = [min(side, 2 + self.most) for side in (5, 20, 30)][-int(rng.integers(1, 4)) :]
        shape = tuple(rng.integers(1, sides).tolist())
        if codec == "HCOMPRESS_1":
            shape = tuple(rng.integers(8, 30, 2).tolist())
        if kind.kind == "f":
            values = (rng.integers(-8000, 8000, shape) / 8).astype(kind)
            values[rng.random(shape) < 0.05] = np.nan
        else:
            limits = np.iinfo(kind) if codec is None else np.iinfo("i1" if kind != "u1" and codec != "PLIO_1" else "u1")
            limits = (limits.min, limits.max) if kind.kind == "i" or limits.min == 0 else (0, limits.max)
            values = rng.integers(*limits, shape, kind, endpoint=True)
        zero = {"i1": -128, "u2": 2**15, "u4": 2**31, "u8": 2**63}.get(kind.name[0] + str(kind.itemsize))
        if zero is None:
            meaning = (1, 0, None) if codec else self.pick([(1, 0, None), (1, 0, None), (0.5, 0, None), (2, -8, None)])
            if kind.kind != "f" and codec is None and self.chance(0.2):
                meaning = (*meaning[:2], 7)
            if kind == "i8" and meaning != (1, 0, None):
                values //= 2**40  # They become floats, which have no more digits.
            return values, Image(values, meaning, codec)
        stored = np.array(values.astype("O") - zero, f"{'u' if kind.name == 'int8' else 'i'}{kind.itemsize}")
        return values, Image(stored, (1, zero, None), codec)

    def new_hdus(self, codec, has_sums):
        """Some HDUs for `write_file`. They join the model as well."""
        given = []
        for _ in range(self.rng.integers(1, 4)):
            cards = self.new_cards()
            what = self.pick(["table", "image", "image", "nothing"])
            one = {"_cards": cards}
            if what == "table" and (self.hdus or given or codec):
                table = self.new_table(FORMS)
                one["_raw_data"], one["_schema"], one["_logical_nulls"] = self.as_arguments(table)
                hdu = table
                table.set_cards([] if any(card[0] == "EXTNAME" for card in cards) else [("EXTNAME", "Table", "")])
            elif what == "nothing":
                hdu = Image(None)
            else:
                one["data"], hdu = self.new_image(codec)
                names = zip(("BSCALE", "BZERO", "BLANK"), hdu.meaning, (1, 0, None))
                if hdu.values() is hdu.pixels or hdu.values().dtype.kind == "f":
                    one["header"] = {name: value for name, value, usual in names if value != usual}
            hdu.has_sums = has_sums
            hdu.set_cards(cards if one.get("header") else in_order(cards))
            given.append(one)
            self.hdus.append(hdu)
        return given

    # ---- the steps ----

    def create(self):
        self.hdus = []
        if self.chance(0.1):
            self.stream_image()
            return
        has_sums, codec = self.chance(), self.pick([None, None, *CODECS])
        options = {"replace": True, "checksum": has_sums}
        if self.chance(0.4):
            table = self.new_table(self.pick([FORMS, ASCII_FORMS]))
            columns, schema, nulls = self.as_arguments(table)
            cards = self.new_cards()
            table.set_cards([] if any(card[0] == "EXTNAME" for card in cards) else [("EXTNAME", "Table", "")])
            table.set_cards(in_order(cards))
            table.has_sums = has_sums
            self.hdus = [Image(None, has_sums=has_sums), table]
            options |= {"schema": schema, "cards": cards, "ascii": table.is_ascii, "logical_nulls": nulls}
            self.call("write_table", self.path, columns, **options)
            return
        if codec:
            self.hdus = [Image(None, has_sums=has_sums)]
        self.call("write_file", self.path, self.new_hdus(codec, has_sums), algorithm=codec, **options)

    def stream_image(self):
        """A new file with one compressed image, which comes in bands."""
        codec = self.pick(["RICE_1", "GZIP_1", "GZIP_2"])
        values, image = self.new_image(codec)
        while values.ndim < 2:
            values, image = self.new_image(codec)
        cards = {name: value for name, value, _ in self.new_cards(with_name=False) if name not in NOTES}
        image.set_cards([(name, value, "") for name, value in cards.items()])
        draft, kind = self.path + ".draft", values.dtype.name
        stream = self.call("ImageStream", draft, values.shape, kind, codec, None, cards, self.pick([0, 0, 50]))
        opened = self.calls[-1]
        self.calls[-1] = lambda: "stream = " + opened()
        step = stream.tile_rows * int(self.rng.integers(1, 4))
        for first in range(0, len(values), step):
            self.call(("stream.write", stream.write), values[first : first + step], first)
        self.call(("stream.close", stream.close))
        self.call("publish_file", draft, self.path, replace=True)
        self.hdus = [Image(None), image]

    def add_hdus(self):
        if len(self.hdus) < 6:
            has_sums, codec = self.chance(), self.pick([None, None, *CODECS])
            given = self.new_hdus(codec, has_sums)
            self.call("write_file", self.path, given, algorithm=codec, checksum=has_sums, at_end=True)

    def add_odd_table(self):
        """As another program could write it: with formats that we have not, and gaps in the heap."""
        if len(self.hdus) < 6:
            table = self.new_table(ODD_FORMS)
            self.call("assemble_file", self.path, [self.odd_bytes(table)], at_end=True)
            self.hdus.append(table)

    def odd_bytes(self, table):
        rng, heap, cells = self.rng, bytearray(), []
        for column in table.columns:
            if column.kind and column.repeat:
                places = []
                for array in column.cells:
                    heap += bytes(rng.integers(0, 3))
                    places.append((len(array), len(heap)))
                    heap += self.stored(column, array)
                cells.append(np.array(places, ">i8" if column.kind == "Q" else ">i4").reshape(table.count, 2))
            elif column.kind:
                cells.append(np.zeros((table.count, 0), "u1"))
            else:
                stored = [self.stored(column, row) for row in column.cells]
                cells.append(
                    np.frombuffer(b"".join(stored), "u1").reshape(table.count, len(stored[0]) if stored else 0)
                )
        rows = b"".join(cell[row].tobytes() for row in range(table.count) for cell in cells)
        table.gap = self.pick([0, 0, 10, 3000]) if heap else 0
        gap = b"?" * table.gap
        width = sum(width_of(column) for column in table.columns)
        cards = [("XTENSION", "BINTABLE"), ("BITPIX", 8), ("NAXIS", 2), ("NAXIS1", width), ("NAXIS2", table.count)]
        cards += [("PCOUNT", len(gap) + len(heap)), ("GCOUNT", 1), ("TFIELDS", len(table.columns))]
        cards += [("THEAP", len(rows) + len(gap))] * bool(gap)
        for i, column in enumerate(table.columns, 1):
            column.cards.pop("TUNIT", None)
            cards += [(f"TTYPE{i}", column.name), (f"TFORM{i}", column.form)]
            cards += [(f"{name}{i}", value) for name, value in column.cards.items()]
        data = rows + gap + heap
        return fits.Header(cards).tostring().encode() + data + bytes(-len(data) % 2880)

    @staticmethod
    def stored(column, numbers):
        """The bytes of some numbers in a file."""
        if column.letter == "X":
            return np.packbits(numbers).tobytes()
        return numbers.astype(numbers.dtype.newbyteorder(">")).tobytes()

    def copy_hdu(self):
        """One more HDU like another one, byte for byte."""
        places = _native.read_places(self.path)
        if 1 < len(places) < 6:
            number = int(self.rng.integers(1, len(places)))
            start, _, end, _ = places[number]
            self.call("assemble_file", self.path, [(self.path, start, end)], at_end=True)
            self.hdus.append(copy.deepcopy(self.hdus[number]))

    def new_rows(self, table, count, are_stored=False, names=None):
        """Rows for the model, and what a writer gets."""
        columns = [column for column in table.columns if names is None or column.name in names]
        new = {column.name: column.draw(self.rng, count) for column in columns}
        given, stored, nulls = {}, [], {}
        for column in columns:
            is_stored = are_stored or self.chance(0.2)
            given[column.name], missing = column.given(self.rng, new[column.name], is_stored)
            if missing is not None:
                nulls[column.name] = missing
            stored += [column.name] * is_stored
        if self.chance(0.2):
            given = dict(reversed(given.items()))
        return new, given, {"stored": stored, "logical_nulls": nulls or None}

    def count_of_rows(self):
        return int(self.pick([1, 2, 1 + self.rng.integers(self.most), self.most]))

    def widened(self, number, table, options, new):
        """Whether all descriptors get longer, for which this also adds to the options."""
        if not self.chance(0.2):
            return False
        options["most_heap"] = 0
        size = fits.Header.fromstring(_native.read_places(self.path)[number][3].decode())
        rows = size["NAXIS1"] * size["NAXIS2"]
        has_heap = rows + size["PCOUNT"] > size.get("THEAP", rows)
        arrays = [column for column in table.columns if column.kind == "P" and column.repeat]
        has_more = any(sum(map(len, new.get(column.name, []))) for column in table.columns if column.kind)
        return (has_heap or has_more) and any(column.name in new for column in arrays)

    def finish_rows(self, table, function, args, options, new, first, count):
        is_wider = self.widened(args[1], table, options, new)
        if is_wider and self.chance(0.3):
            self.unchanged(lambda: self.call(function, *args, may_widen=False, **options) is False)
        options |= self.how()
        assert self.call(function, *args, **options) is True
        self.after_rows(table, new, first, count, is_wider)

    @staticmethod
    def after_rows(table, new, first, count, is_wider):
        table.replace(first, count, new)
        if is_wider:
            for column in table.columns:
                if column.repeat:
                    column.form = column.form.replace("P", "Q")
                    column.kind = column.kind and "Q"

    def append(self):
        number, table = self.any_of(Table)
        if table:
            new, given, options = self.new_rows(table, self.count_of_rows())
            args = (self.path, number, given)
            self.finish_rows(table, "append_rows", args, options, new, table.count, 0)

    def append_plain(self):
        number, table = self.any_of(Table)
        if table:
            new, given, options = self.new_rows(table, self.count_of_rows())
            how = self.how()
            # This function knows nothing of truth values that are missing.
            if options["logical_nulls"] or not self.call("append_plain", self.path, number, given, **how):
                assert self.call("append_rows", self.path, number, given, **options, **how)
            self.after_rows(table, new, table.count, 0, False)

    def insert(self):
        number, table = self.any_of(Table)
        if table:
            new, given, options = self.new_rows(table, self.count_of_rows())
            first = int(self.rng.integers(table.count + 1))
            self.finish_rows(table, "insert_rows", (self.path, number, first, given), options, new, first, 0)

    def update(self):
        number, table = self.any_of(Table)
        if table and table.count:
            first = int(self.rng.integers(table.count))
            count = min(self.count_of_rows(), table.count - first)
            names = [name for name in table.names() if self.chance()] or table.names()
            new, given, options = self.new_rows(table, count, names=names)
            self.finish_rows(table, "update_rows", (self.path, number, first, given), options, new, first, count)

    def delete(self):
        number, table = self.any_of(Table)
        if table and table.count:
            first, count = int(self.rng.integers(table.count)), self.count_of_rows()
            self.call("delete_rows", self.path, number, first, count, **self.how())
            nothing = {column.name: column.draw(self.rng, 0) for column in table.columns}
            table.replace(first, min(count, table.count - first), nothing)

    def drop(self):
        number, table = self.any_of(Table)
        if table and len(table.columns) > 1:
            names = [str(name) for name in self.rng.permutation(table.names())[: self.rng.integers(1, 3)]]
            names = names[: len(table.columns) - 1]
            self.call("drop_columns", self.path, number, names, **self.how())
            table.columns = [column for column in table.columns if column.name not in names]

    def add_column(self):
        """Behind the others, in a new file, as torchfits does it. The cells come from this file and another one."""
        number, table = self.any_of(Table)
        is_simple = table and table.count and not table.is_ascii and not any(column.kind for column in table.columns)
        if not is_simple or len(table.columns) > 8:
            return
        draft, alone = self.path + ".draft", self.path + ".alone"
        new = self.new_table([form for form in FORMS if form[1] not in "PQ"], table.count)
        [column] = new.columns = new.columns[:1]
        column.name = f"New{len(self.calls)}"
        start, data, end, header = _native.read_places(self.path)[number]
        if fits.Header.fromstring(header.decode())["PCOUNT"]:
            return  # A dropped column has left its arrays.
        columns, schema, nulls = self.as_arguments(new)
        self.call("write_table", alone, columns, schema=schema, logical_nulls=nulls)
        _, (_, cells, _, other) = _native.read_places(alone)
        header, other = (fits.Header.fromstring(text.decode()) for text in (header, other))
        width, more = header["NAXIS1"], other["NAXIS1"]
        header["NAXIS1"], header["TFIELDS"] = width + more, len(table.columns) + 1
        for name in "TTYPE TFORM TSCAL TZERO TNULL TUNIT TDIM".split():
            if f"{name}1" in other:
                header[f"{name}{len(table.columns) + 1}"] = other[f"{name}1"]
        for name in ("CHECKSUM", "DATASUM"):
            header.remove(name, ignore_missing=True)
        rows = (table.count, [(self.path, data, width), (alone, cells, more)], [(0, 0, width), (1, 0, more)])
        fill = bytes(-table.count * (width + more) % 2880)
        pieces = [(self.path, 0, start), header.tostring().encode(), rows, fill, (self.path, end, None)]
        self.call("assemble_file", draft, pieces)
        before = copy.deepcopy(self.hdus)
        self.call("publish_file", draft, self.path, replace=True)
        for held in self.held:
            held[-1] = before if held[-1] is self.hdus else held[-1]
        os.unlink(alone)
        self.calls.append(lambda: "os.unlink(path + '.alone')")
        table.columns.append(column)
        table.has_sums, had_sums = False, table.has_sums
        if had_sums:
            self.call("write_checksums", self.path, number)
            table.has_sums = True

    def rename(self):
        number, table = self.any_of(Table)
        if table:
            old = [name for name in table.names() if self.chance()]
            new = self.rng.permutation(old).tolist() if self.chance() else [f"new'{name}"[:60] for name in old]
            names = dict(zip(old, new))
            self.call("rename_columns", self.path, number, names, **self.how())
            for column in table.columns:
                column.name = names.get(column.name, column.name)

    def stream(self):
        number, table = self.any_of(Table)
        if not table:
            return
        stream = self.call("TableStream", self.path, number)
        opened = self.calls[-1]
        self.calls[-1] = lambda: "stream = " + opened()
        width = stream.row_bytes
        is_simple = not any(column.kind for column in table.columns) and not table.is_ascii and width
        for _ in range(self.rng.integers(4)):
            new, given, options = self.new_rows(table, self.count_of_rows(), are_stored=True)
            if is_simple and self.chance():
                rows = np.zeros((len(next(iter(new.values()))), width), "u1")
                at = 0
                for column in table.columns:
                    size = width_of(column)
                    cells = [np.frombuffer(self.stored(column, row), "u1") for row in new[column.name]]
                    rows[:, at : at + size] = np.reshape(cells, (len(rows), size))
                    at += size
                self.call(("stream.write_bytes", stream.write_bytes), rows)
            else:
                self.call(("stream.write", stream.write), given, options["logical_nulls"])
            table.replace(table.count, 0, new)
            assert stream.num_rows == table.count
        if self.chance(0.7):
            self.call(("stream.close", stream.close))
        self.calls.append(lambda: "del stream")

    def write_cards(self):
        number, _ = self.any_of(Hdu)
        hdu, cards = self.hdus[number], self.new_cards(most=self.pick([1, 4, 50]))
        given = [card if card[2] or self.chance() else card[:2] for card in cards]
        self.call("write_cards", self.path, number, given, **self.how())
        hdu.set_cards(cards)

    def describe_column(self):
        """Cards that say something else about the numbers of a column."""
        number, table = self.any_of(Table)
        if table and not table.is_ascii:
            index = int(self.rng.integers(len(table.columns)))
            column = table.columns[index]
            new = {"TUNIT": self.pick(["km", "a long unit " * 7 + "end"])}
            if column.letter in "BIJK":
                new = self.pick([new, {"TNULL": 3}, {"TSCAL": 0.5, "TZERO": 1.0}, {"TSCAL": 1.0, "TZERO": 0.0}])
            cards = [(f"{name}{index + 1}", value, "") for name, value in new.items()]
            self.call("write_cards", self.path, number, cards, **self.how())
            column.cards |= new

    def delete_key(self):
        number, hdu = self.any_of(Hdu)
        # The first comments of a file are those of CFITSIO.
        keys = [card[0] for card in hdu.cards if card[0] and (number or card[0] != "COMMENT")]
        if keys:
            key = self.pick(keys)
            self.call("delete_key", self.path, number, self.pick([key, key.lower()]), **self.how())
            del hdu.cards[hdu.place(key)]

    def write_sums(self):
        number, hdu = self.any_of(Hdu)
        self.call("write_checksums", self.path, number, only_header=self.chance(), **self.how())
        if hdu.has_sums:
            sum = _native.read_keys(self.path, number, ["DATASUM"])["DATASUM"]
            self.call("write_datasum", self.path, number, str(sum), **self.how())
        hdu.has_sums = True

    def write_box(self):
        images = [(i, hdu) for i, hdu in enumerate(self.hdus) if isinstance(hdu, Image) and hdu.pixels is not None]
        images = [(i, hdu) for i, hdu in images if hdu.codec is None]
        if not images:
            return
        number, image = self.pick(images)
        self.changed.add(number)
        start = [int(self.rng.integers(side)) for side in image.pixels.shape]
        shape = [int(self.rng.integers(1, side - at + 1)) for side, at in zip(image.pixels.shape, start)]
        place = tuple(slice(at, at + side) for at, side in zip(start, shape))
        # The pixels of another part of the same image fit into this one.
        pixels = image.pixels.copy()
        pixels[place] = np.flip(pixels)[tuple(map(slice, shape))]
        new = Image(pixels, image.meaning)
        given = new.values()[place]
        if given.dtype.kind in "iu" and given.itemsize < 8 and self.chance(0.3):
            given = given.astype(self.pick(["i8", "f8", ">f8", ">i4" if given.itemsize < 4 else "i8"]))
        elif given.dtype.kind == "f" and self.chance(0.3):
            given = given.astype(">f8")
        left = self.call("write_box", self.path, number, start, given)
        if left is not None:
            assert (left, image.has_sums) == (number, True)
            self.call("write_checksums", self.path, number)
        image.pixels = pixels

    def set_threads(self):
        self.call("set_threads", self.pick([1, 2, 4]))

    # ---- steps that fail ----

    def unchanged(self, work):
        """Something that changes nothing in the file, which it says by being false, or with an error."""
        before = open(self.path, "rb").read()
        assert work(), "it should have failed"
        assert open(self.path, "rb").read() == before, "the file has changed"
        assert os.listdir(self.folder) == [os.path.basename(self.path)], "it left something behind"

    def fails(self, name, *args, **options):
        def work():
            try:
                self.call(name, *args, **options)
            except ERRORS as error:
                kind, call = type(error).__name__, self.calls[-1]
                self.calls[-1] = lambda: f"with pytest.raises({kind}):\n        {call()}"
                assert str(error), "the error says nothing"
                return True

        self.unchanged(work)

    def refuse_rows(self):
        number, table = self.any_of(Table)
        if not table:
            return
        count = self.count_of_rows()
        _, given, options = self.new_rows(table, count)
        column = self.pick(table.columns)
        wrong = given | {column.name: self.wrong_values(column, count, len(table.columns) > 1)}
        if wrong[column.name] is None:
            wrong["no such column"] = np.zeros(count)
        first = int(self.rng.integers(table.count + 1))
        options |= self.how()
        self.fails("append_rows", self.path, number, wrong, **options)
        self.fails("insert_rows", self.path, number, first, wrong, **options)
        if table.count >= first + count:
            self.fails("update_rows", self.path, number, first, wrong, **options)
        self.fails("update_rows", self.path, number, max(table.count - count + 1, 0), given, **options)
        self.fails("insert_rows", self.path, number, table.count + 1, given, **options)
        with contextlib.suppress(TypeError):
            assert self.call("append_plain", self.path, number, wrong, **self.how()) is False
        stream = _native.TableStream(self.path, number)
        self.fails(("_native.TableStream(path, number).write", stream.write), wrong)
        stream.close()

    def wrong_values(self, column, count, are_more):
        """Something that a column cannot have, or None if this knows of nothing."""
        row = int(self.rng.integers(count))
        if self.chance(0.2) and count > 1 and are_more:
            # A row is missing, which only the other columns can tell.
            values, _ = column.given(self.rng, column.draw(self.rng, count - 1), False)
            return values
        if column.is_text:
            texts = ["a"] * count
            texts[row] = self.pick(["a\nb", "é", "\0b", "\x7f"][: 4 if column.repeat > 1 else 2])
            return texts if column.repeat else None
        if column.kind:
            arrays = [np.zeros(3, "u1") for _ in range(count)]
            wrong = {"A": np.array([65, 10], "u1"), "X": np.ones(2, "f8"), "L": np.ones(2, "f8")}
            arrays[row] = wrong.get(column.letter, np.array([1, 1e300 if column.letter in "EC" else math.inf]))
            if column.letter in "CMD":
                arrays = [np.array(["a"])] * count
            return arrays
        if self.chance(0.3) and not column.is_ascii:
            return np.zeros((count, column.repeat + 1))
        if column.letter in "BIJK" and "TNULL" not in column.cards or column.is_ascii:
            values = np.zeros((count, 1 if column.is_ascii else column.repeat))
            values[row] = self.pick([np.nan, np.inf, 1e200 if column.letter not in "ED" else -np.inf])
            return values[:, 0] if values.shape[1] == 1 else values if values.shape[1] else None
        return ["a"] * count if column.letter in "EDCMXLBIJK" else None

    def refuse_changes(self):
        number = int(self.rng.integers(len(self.hdus)))
        hdu, how = self.hdus[number], self.how()
        name = self.pick(["write_cards", "delete_key", "rows", "columns", "box", "new", "hdu", "table"])
        good = [("KEY-1", 5, "a comment"), ("NOTE", "x" * 300, "")]
        if name == "write_cards":
            wrong = [("NOTE", "a\nb"), ("NOTE", "é"), ("A\nB", 1), ("A=B", 1), ("NOTE", object())]
            wrong += [("EXPTIME", math.nan), ("EXPTIME", math.inf), ("HISTORY", "a\tb"), ("HISTORY", 5), ("N" * 80, 1)]
            wrong += [("NOTE", 5, "a\ncomment"), ("NOTE",), ("NOTE", 10**80)]
            self.fails("write_cards", self.path, number, [*good, self.pick(wrong)], **how)
        elif name == "delete_key":
            self.fails("delete_key", self.path, number, self.pick(["NAXIS", "NOTTHERE", "", "é", "TFIELDS"]), **how)
        elif name == "hdu":
            for function, *args in [("write_cards", good), ("delete_key", "NOTE"), ("delete_rows", 0, 1)]:
                self.fails(function, self.path, len(self.hdus) + self.pick([0, 3, 2**40]), *args, **how)
        elif name == "box":
            box = np.zeros([2] * (3 if not isinstance(hdu, Image) or hdu.pixels is None else hdu.pixels.ndim))
            start = [0] * box.ndim
            if isinstance(hdu, Image) and hdu.pixels is not None and hdu.codec is None:
                wrong = [(box, [*start[1:], hdu.pixels.shape[-1] - 1]), (box, [-1, *start[1:]]), (box, [*start, 0])]
                box, start = self.pick(wrong)
                if hdu.pixels.dtype.kind != "f" and self.chance():
                    box, start = np.full(box.shape, 1e300), [0] * box.ndim
                    box = box[tuple(slice(0, 1) for _ in box.shape)]
            self.fails("write_box", self.path, number, start, box)
        elif name == "new":
            cards = [*good, ("NOTE", "a\nb")]
            first = {"data": np.arange(5000)}
            wrong = [{"data": np.zeros(3, "c8")}, {"data": np.zeros(3), "_cards": cards}, {"data": np.array(5)}]
            wrong += [
                {"_raw_data": {"a": np.zeros(2), "b": np.zeros(3)}},
                {"_raw_data": {"a": ["a", "é"]}},
                {"data": 5},
            ]
            wrong += [{"_raw_data": {"a": [np.zeros(9000), np.array([1e300])]}, "_schema": {"a": {"format": "1PE"}}}]
            self.fails("write_file", self.path, [first, self.pick(wrong)], at_end=True)
            self.fails("write_file", self.path, [first, self.pick(wrong)], replace=True)
            self.fails("write_file", self.path, [first], replace=self.pick([None, False]))
            self.fails("assemble_file", self.path, [bytes(2880), (self.path, 5, 2**50)], at_end=True)
            self.fails("assemble_file", self.path, [bytes(2880)])
        elif not isinstance(hdu, Table):
            self.fails("append_rows", self.path, number, {"A": np.zeros(3)}, **how)
            self.fails("delete_rows", self.path, number, 0, 1, **how)
            self.fails("drop_columns", self.path, number, ["A"], **how)
            self.fails("rename_columns", self.path, number, {"A": "B"}, **how)
            self.fails("TableStream", self.path, number)
        elif name == "rows":
            self.fails("delete_rows", self.path, number, hdu.count, 1, **how)
        else:
            old = self.pick(hdu.names())
            for new in ["", "é", "a\nb", "x" * 69, "'" * 35, *[other for other in hdu.names() if other != old][:1]]:
                self.fails("rename_columns", self.path, number, {old: new}, **how)
            self.fails("rename_columns", self.path, number, {old: "good", "no such column": "good, too"}, **how)
            self.fails("drop_columns", self.path, number, [old, "no such column"], **how)

    # ---- who reads the file ----

    def judge(self, rng, is_last):
        """Compare everything that the readers find with the model."""
        content = open(self.path, "rb").read()
        assert len(content) % 2880 == 0
        assert os.listdir(self.folder) == [os.path.basename(self.path)], "it left something behind"
        parts = split(content)
        assert len(parts) == len(self.hdus), "the number of HDUs"
        for number, ((header, data), hdu) in enumerate(zip(parts, self.hdus)):
            with about(f"HDU {number} in the bytes of the file"):
                check_cards(header, hdu)
                if isinstance(hdu, Table):
                    check_stored(header, data, hdu)
                elif hdu.codec is None:
                    pixels = np.zeros(0) if hdu.pixels is None else hdu.pixels
                    stored = pixels.astype(pixels.dtype.newbyteorder(">")).tobytes()
                    assert data == stored + bytes(-len(stored) % 2880)
                    axes = [header[f"NAXIS{i}"] for i in range(header["NAXIS"], 0, -1)]
                    assert axes == ([] if hdu.pixels is None else list(hdu.pixels.shape))
        for held in self.held:
            with about(f"{held[0]} that was open before"):
                READERS[held[0]][1](held[1], held[2], rng)
        for name, (open_, check) in READERS.items():
            if is_last or rng.random() < 0.5:
                with about(name):
                    check(open_(self.path), self.hdus, rng)
        for name, check in OTHERS.items():
            if is_last or rng.random() < 0.2:
                with about(name):
                    check(self.path, self.hdus)
        if len(self.held) < 6 and rng.random() < 0.3:
            name = ["FitsFile", "tables", "images"][rng.integers(3)]
            self.held.append([name, READERS[name][0](self.path), self.hdus])


def name_of(ending):
    """The name of a file in a call."""
    return f"path + {ending!r}" if ending else "path"


def in_order(cards):
    """Cards of a new HDU. The ones with values come first."""
    return [card for card in cards if card[0] not in NOTES] + [card for card in cards if card[0] in NOTES]


def width_of(column):
    """The bytes of a cell in a binary table."""
    if column.kind:
        return (8 if column.kind == "P" else 16) * min(column.repeat, 1)
    if column.letter == "X":
        return (column.repeat + 7) // 8
    return column.repeat * (np.dtype(NUMBERS[column.letter]).itemsize if column.letter in NUMBERS else 1)


@contextlib.contextmanager
def about(what):
    """An error says who has found it."""
    try:
        yield
    except BaseException as error:
        error.add_note(f"found by: {what}")
        raise


# ---- the bytes of the file ----


def split(content):
    """The header and the data of each HDU, without any library but for the cards."""
    parts, at = [], 0
    while at < len(content):
        end = (
            next(end for end in itertools.count(at, 2880) if content[end : end + 2880].rstrip().endswith(b"END")) + 2880
        )
        text = content[at:end].decode("ascii")
        assert text.isprintable()
        header = fits.Header.fromstring(text)
        axes = [header[f"NAXIS{i}"] for i in range(1, header["NAXIS"] + 1)]
        size = abs(header["BITPIX"]) // 8 * (math.prod(axes) + header.get("PCOUNT", 0)) if axes else 0
        at = end + -(-size // 2880) * 2880
        assert at <= len(content), "the file ends too early"
        fill = b" " if header.get("XTENSION") == "TABLE" else b"\0"
        assert content[end + size : at].strip(fill) == b"", "what fills the last block"
        parts.append((header, content[end:at]))
    return parts


def check_cards(header, hdu):
    """Whether these are the cards of the model."""
    of_columns = {}
    columns = hdu.columns if isinstance(hdu, Table) else []
    found = []
    for card in header.cards:
        key, value = card.keyword, None if isinstance(card.value, fits.card.Undefined) else card.value
        match = re.fullmatch("(TNULL|TSCAL|TZERO|TUNIT|TDIM|TDISP)([0-9]+)", key)
        if match:
            of_columns.setdefault(int(match[2]), {})[match[1]] = value
        elif not OF_LAYOUT.fullmatch(key) and (key or value) and not str(value).startswith(OF_CFITSIO):
            found.append([key, value, card.comment])
    wanted = [card for card in hdu.cards if card[0] != "EXTNAME"]
    for (_, _, comment), card in zip(found, wanted):
        # A long text leaves less room for the comment behind it, and what has no room is gone.
        if len(str(card[1])) > 40 and card[2].startswith(comment):
            card[2] = comment
    assert found == wanted, "the cards"
    assert header.get("EXTNAME") == hdu.name, "EXTNAME"
    if columns:
        assert of_columns == {i: column.cards for i, column in enumerate(columns, 1) if column.cards}, "column cards"
    assert ("DATASUM" in header, "CHECKSUM" in header) == (hdu.has_sums,) * 2, "whether there are checksums"


def check_stored(header, data, table):
    """Whether these bytes are the rows of the model."""
    row, rows = header["NAXIS1"], header["NAXIS2"]
    assert (rows, header["TFIELDS"]) == (table.count, len(table.columns)), "rows and columns"
    assert header["XTENSION"] == ("TABLE" if table.is_ascii else "BINTABLE")
    heap, at = data[header.get("THEAP", row * rows) :], 0
    cells = np.frombuffer(data, "u1", row * rows).reshape(rows, row)
    for i, column in enumerate(table.columns, 1):
        form = header[f"TFORM{i}"]
        assert header[f"TTYPE{i}"] == column.name, "the names of the columns"
        assert form.split("(")[0] == column.form, "TFORM"
        if table.is_ascii:
            start, size = header[f"TBCOL{i}"] - 1, int(re.search(r"\d+", form)[0])
            here = cells[:, start : start + size]
            if not column.is_text:
                fields = [bytes(cell).decode().replace("D", "E") for cell in here]
                here = np.array([float(field) for field in fields]).reshape(rows, 1)
        else:
            size = width_of(column)
            here = numbers_in(cells[:, at : at + size].tobytes(), column, (rows, column.repeat))
            at += size
        if not column.kind:
            assert np.array_equal(here, column.cells, equal_nan=here.dtype.kind in "fc"), f"numbers of {column}"
            continue
        kind = ">i8" if column.kind == "Q" else ">i4"
        places = np.frombuffer(cells[:, at - size : at].tobytes(), kind).reshape(rows, 2 * min(column.repeat, 1))
        for place, wanted in zip(places.tolist(), column.cells):
            count, start = place or (0, 0)
            assert count == len(wanted), f"the length of an array of {column}"
            size = math.ceil(count / 8) if column.letter == "X" else count * wanted.dtype.itemsize
            array = numbers_in(heap[start : start + size], column, (count,))
            assert np.array_equal(array, wanted, equal_nan=wanted.dtype.kind in "fc"), f"an array of {column}"
    assert table.is_ascii or at == row, "NAXIS1"


def numbers_in(stored, column, shape):
    """The numbers of cells that lie side by side."""
    if column.kind and len(shape) == 2:
        return np.zeros(0)
    if math.prod(shape) == 0:
        return np.zeros(shape)
    if column.letter == "X":
        bits = np.unpackbits(np.frombuffer(stored, "u1").reshape(*shape[:-1], -1), axis=-1)
        return bits[..., : shape[-1]].astype(bool)
    if column.letter in "AL":
        return np.frombuffer(stored, "u1").reshape(shape)
    kind = np.dtype(NUMBERS[column.letter])
    return np.frombuffer(stored, kind.newbyteorder(">")).astype(kind).reshape(shape)


# ---- the readers ----


def same_column(found, column, rows, is_ascii):
    """Whether somebody has read these rows of a column."""
    wanted = column.values(rows)
    if column.kind:
        values, starts = map(np.asarray, found)
        assert starts.tolist() == np.cumsum([0, *map(len, wanted)]).tolist(), f"where arrays of {column} begin"
        wanted = np.concatenate([values[:0], *wanted])
        return same(values, wanted)
    found = np.asarray(found)
    if "TDIM" in column.cards:
        found = found.reshape(len(rows), column.repeat)
    if is_ascii and not column.is_text:
        return np.array_equal(found.astype("f8"), wanted)
    return same(found, wanted)


def check_table(table, wanted, rng):
    """Everything, and some columns of some rows."""
    count, names = wanted.count, wanted.names()
    assert (table.num_rows, table.columns) == (count, names)
    start, stop = sorted(rng.integers(0, count + 1, 2).tolist())
    some = rng.integers(0, count, rng.integers(0, 9)).tolist() if count else []
    few = [str(name) for name in rng.permutation(names)[: rng.integers(1, 4)]]
    everything = range(count)
    ways = [
        (None, {}, everything),
        (few, {"start": start, "stop": stop}, range(start, stop)),
        (few, {"rows": some}, some),
    ]
    columns = {column.name: column for column in wanted.columns}
    for chosen, how, rows in ways:
        rows, found = list(rows), table.read(chosen, **how)
        assert list(found) == (chosen or names)
        for name, values in found.items():
            assert same_column(values, columns[name], rows, wanted.is_ascii), (how, columns[name])
        # Arrow has no complex numbers.
        others = [name for name in found if columns[name].letter not in "CM"]
        batch = pa.record_batch(table.read_arrow(others, **how))
        assert (batch.num_rows, batch.schema.names) == (len(rows), others)
        for name in batch.schema.names:
            check_arrow(batch.column(name).to_pylist(), columns[name], rows)
    for column in wanted.columns:
        if column.repeat != 1 or column.kind or column.letter not in "BIJKED" or not count:
            continue
        values, missing = (part.reshape(-1) for part in column.mean(column.cells))
        missing = missing | (values != values)
        literal = values[rng.integers(count)].item()
        if literal != literal:
            continue
        sign, holds = [("==", values == literal), ("<", values < literal), (">=", values >= literal)][rng.integers(3)]
        test = ("cmp", column.name, sign, literal)
        kept = np.flatnonzero(holds & ~missing).tolist()
        assert table.find(test).tolist() == kept, (test, column)
        for name, found in table.read(few, where=test).items():
            assert same_column(found, columns[name], kept, wanted.is_ascii), (test, columns[name])


def check_arrow(found, column, rows):
    """Lists of Python, with None for what is missing."""
    assert len(found) == len(rows)
    if column.is_text or column.letter == "A":
        wanted = [column.cells[row].tobytes().rstrip() for row in rows]
        assert [bytes(cell or b"").rstrip() for cell in found] == wanted, column
        return
    if not rows:
        return
    cells = [column.cells[row].reshape(-1) for row in rows]
    found = [cell if isinstance(cell, list) else [cell] for cell in found]
    assert list(map(len, found)) == list(map(len, cells)), column
    values, missing = column.mean(np.concatenate(cells))
    wanted = [None if gone or value != value else value for value, gone in zip(values.tolist(), missing.tolist())]
    assert [None if value is None or value != value else value for cell in found for value in cell] == wanted, column


def tables_of(hdus):
    return [(number, hdu) for number, hdu in enumerate(hdus) if isinstance(hdu, Table)]


def images_of(hdus):
    return [(number, hdu) for number, hdu in enumerate(hdus) if isinstance(hdu, Image)]


def same_pixels(found, wanted):
    """Whether these are the pixels. Which floats they become is for the reader to say."""
    found = np.asarray(found)
    if wanted is None:
        return found.size == 0
    found = found.astype(found.dtype.newbyteorder("="))
    if wanted.dtype.kind != "f":
        return same(found, wanted)
    return found.dtype.kind == "f" and np.array_equal(found, wanted.astype(found.dtype), equal_nan=True)


def check_file(file, hdus, rng):
    assert file.num_hdus() == len(hdus)
    for number, table in tables_of(hdus):
        check_table(file.table(number), table, rng)
        assert (file.nrows(number), file.colnames(number)) == (table.count, table.names())
    for number, image in images_of(hdus):
        assert same_pixels(file.read_image(number), image.values()), number
        assert same_pixels(file.read_image(number, raw=True), image.pixels), number
        if image.pixels is not None and image.pixels.ndim >= 2:
            (y1, y2), (x1, x2) = (sorted(rng.integers(0, side + 1, 2).tolist()) for side in image.pixels.shape[-2:])
            assert same_pixels(file.read_window(number, x1, y1, x2, y2), image.values()[..., y1:y2, x1:x2]), number
    for number, hdu in enumerate(hdus):
        check_values(file.header_text(number), hdu)
    names = [hdu.name and hdu.name.upper() for hdu in hdus]
    for name in set(names) - {None, ""}:
        assert file.find(name) == names.index(name)


def check_values(text, hdu):
    """The values of keywords in the text of a header."""
    values = {}
    _native.parse_header(text, tuple, values)
    values = {name.removeprefix("HIERARCH "): value for name, value in values.items()}
    for key, value, _ in hdu.cards:
        assert key in NOTES or values[key] == value, (key, value, values[key])


def by_name(path):
    """Every function that takes the name of the file."""
    return path


def check_functions(path, hdus, rng):
    assert _native.read_num_hdus(path) == len(hdus)
    for number, hdu in enumerate(hdus):
        check_values(_native.read_header_string(path, number), hdu)
        assert _native.verify_checksums(path, number) == ((1, 1) if hdu.has_sums else (0, 0)), "checksums"
    for number, table in tables_of(hdus):
        check_table(_native.Table(path, number), table, rng)
        assert _native.read_nrows(path, number) == table.count
        assert _native.read_colnames(path, number) == table.names()
    images = images_of(hdus)
    for number, image in images:
        assert same_pixels(_native.read_image(path, number), image.values()), number
    found = _native.read_hdus(path, [number for number, _ in images])
    assert all(same_pixels(*pair) for pair in zip(found, [image.values() for _, image in images], strict=True))


def pack(path):
    """A copy that is packed as a whole."""
    target = os.path.dirname(path) + ".fits.gz"
    if os.path.exists(target):
        os.unlink(target)
    _native.pack_gzip(path, target)
    return target


def check_core(path, hdus, rng):
    """`torchfits.open_image` and `torchfits.image.info`."""
    about_all = torchfits.image.info(path)
    assert len(about_all) == len(hdus)
    for one, (number, hdu) in zip(about_all, enumerate(hdus)):
        assert (one.number, one.name) == (number, hdu.name or None)
        if isinstance(hdu, Table):
            assert one.shape == (hdu.count, len(hdu.columns))
        elif hdu.pixels is not None:
            assert one.shape == hdu.pixels.shape
            with torchfits.open_image(path, hdu=number, framework="numpy") as image:
                assert same_pixels(image.read(), hdu.values()), number


def open_tables(path):
    with _native.FitsFile(path) as file:
        kinds = [file.hdu_type(number) for number in range(file.num_hdus())]
    return {number: _native.Table(path, number) for number, kind in enumerate(kinds) if kind.endswith("TABLE")}


def check_tables(tables, hdus, rng):
    for number, table in tables.items():
        check_table(table, hdus[number], rng)


def open_images(path):
    with _native.FitsFile(path) as file:
        images = [number for number in range(file.num_hdus()) if file.hdu_type(number) == "IMAGE"]
        return {number: _native.ImageReader(path, number) for number in images if len(file.shape(number)) > 1}


def check_images(images, hdus, rng):
    for number, image in images.items():
        values = hdus[number].values()
        (y1, y2), (x1, x2) = (sorted(rng.integers(0, side + 1, 2).tolist()) for side in values.shape[-2:])
        assert (image.height, image.width) == values.shape[-2:]
        assert same_pixels(image.read(x1, y1, x2, y2), values[..., y1:y2, x1:x2])
        size = [int(rng.integers(1, side + 1)) for side in values.shape[-2:]]
        corners = [[int(rng.integers(0, side - some + 1)) for side, some in zip(values.shape[-2:], size)] for _ in "ab"]
        found = image.read_cutouts([(x, y) for y, x in corners], size[1], size[0])
        for one, (y, x) in zip(np.asarray(found), corners, strict=True):
            assert same_pixels(one, values[..., y : y + size[0], x : x + size[1]])


READERS = {
    "FitsFile": (_native.FitsFile, check_file),
    "tables": (open_tables, check_tables),
    "images": (open_images, check_images),
    "functions of _native": (by_name, check_functions),
    "torchfits.open_image": (by_name, check_core),
    "a packed copy": (pack, check_functions),
}


# ---- other programs ----


def plain(rows):
    """Rows as every program should read them. No program tells the blanks at the end of a text from nothing."""
    rows = [row.decode() if isinstance(row, bytes) else row for row in rows]
    return [row.rstrip() if isinstance(row, str) else np.asarray(row).reshape(-1) for row in rows]


def same_rows(found, column, rtol=0.0):
    """Whether another program has found the numbers of a column, which can be of another type."""
    count = len(column.cells)
    found = plain(found)
    if column.is_text:
        return found == [row.tobytes().decode().rstrip() for row in column.cells]
    wanted = [np.asarray(row).reshape(-1) for row in column.values(list(range(count)))]
    if column.letter == "A":
        texts = ["".join(row.tolist()) if row.dtype.kind in "SU" else row for row in map(np.asarray, found)]
        return [str(text).rstrip() for text in texts] == [row.tobytes().decode().rstrip() for row in wanted]
    if len(found) != count:
        return False
    if "TNULL" in column.cards:
        # To Astropy, the number that stands for a missing value in a column with a scale is one like all others.
        found = [
            np.where(numbers == numbers, row, np.nan) for row, numbers in zip(found, wanted) if len(row) == len(numbers)
        ]
    has_same_lengths = list(map(len, found)) == list(map(len, wanted))
    return not count or has_same_lengths and np.allclose(*map(np.concatenate, (found, wanted)), rtol, 0, equal_nan=True)


def judge_astropy(path, hdus):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("error", fits.verify.VerifyWarning)
        warnings.filterwarnings("error", ".*(Checksum|Datasum) verification failed.*")
        with fits.open(path, memmap=False, checksum=True) as file:
            assert len(file) == len(hdus)
            for number, (theirs, ours) in enumerate(zip(file, hdus)):
                if isinstance(ours, Image):
                    if ours.codec == "BZIP2_1" or ours.codec == "PLIO_1" and ours.meaning != (1, 0, None):
                        continue  # It does not know the first one, and reads unsigned numbers of the other one wrongly.
                    # It gives the numbers of an image with BLANK as floats of 32 bits.
                    data = np.zeros(0) if theirs.data is None else theirs.data
                    assert same_pixels(data, ours.values()) or data.dtype.kind == "f", number
                    assert ours.pixels is None or np.allclose(data, ours.values(), 1e-6, equal_nan=True), number
                    continue
                if (
                    ours.is_ascii
                    and not ours.count
                    or any(re.search("0[PQ]|[PQ]X", column.form) for column in ours.columns)
                ):
                    continue  # which it cannot read
                assert len(theirs.data) == ours.count
                for column in ours.columns:
                    if column.repeat and not (column.kind and column.letter in "XL") and column.form != "12A4":
                        if not has_usual_scale(column, "K"):
                            continue
                        assert same_rows(theirs.data[column.name], column, 1e-6), (number, column)
        with fits.open(path) as file:
            file.verify("exception")


def has_usual_scale(column, fails_with):
    """Whether another program gives the values of a column as it should. None does it for all arrays with a scale."""
    cards = column.cards
    is_plain = (cards.get("TSCAL", 1), cards.get("TZERO", 0)) in ((1, 0), (1, SHIFTS.get(column.letter)))
    if column.kind or column.letter in "CM":
        return not cards.keys() & {"TSCAL", "TZERO"}
    return is_plain or column.letter not in fails_with


def judge_cfitsio(path, hdus):
    if any(isinstance(hdu, Table) and hdu.gap for hdu in hdus):
        return  # It does not find the HDUs behind this one.
    with fitsio.FITS(path, vstorage="object") as file:
        assert len(file) == len(hdus)
        for number, ours in enumerate(hdus):
            theirs = file[number]
            if isinstance(ours, Image):
                is_odd = ours.pixels is None or ours.codec == "BZIP2_1" or ours.meaning[2] is not None
                # It reads no unsigned numbers of 64 bits, and gives whole numbers for scaled ones.
                if not is_odd and (ours.pixels.dtype != "i8" or ours.meaning == (1, 0, None)):
                    assert np.allclose(theirs.read(), ours.values(), 1e-6, equal_nan=True), number
                continue
            assert theirs.get_nrows() == ours.count and theirs.get_colnames() == ours.names()
            for column in ours.columns:
                # It cannot read nothing, writes past the end of its memory for texts in an ASCII table, and has no
                # arrays of bits.
                is_odd = not column.repeat or not ours.count or (ours.is_ascii and column.is_text)
                is_odd = (
                    is_odd
                    or column.letter == "X"
                    or column.form == "12A4"
                    or column.kind + column.letter in ("PL", "QL")
                )
                if is_odd or not has_usual_scale(column, "BIJKED"):
                    continue
                found = theirs.read_column(column.name)
                if column.letter == "L":
                    found = found.astype(bool)
                assert same_rows(found, column, 1e-6), (number, column)


OTHERS = {"Astropy": judge_astropy, "CFITSIO": judge_cfitsio}


# ---- playing ----

STEP_NAMES = "append append insert insert update update delete drop rename stream append_plain write_cards write_cards "
STEP_NAMES += "add_column add_column describe_column delete_key write_sums write_box write_box add_hdus add_odd_table "
STEP_NAMES += "copy_hdu create set_threads refuse_rows refuse_rows refuse_changes refuse_changes refuse_changes"


def parts_of(path):
    """The bytes of each HDU."""
    with open(path, "rb") as file:
        content = file.read()
    return [content[start:end] for start, _, end, _ in _native.read_places(path)]


def play(folder, seed, steps, most):
    """Play some steps of a story. The one with the number 0 always makes a file."""
    folder.mkdir(exist_ok=True)
    for name in folder.iterdir():
        name.unlink()
    story = Story(folder, most)
    try:
        for step in steps:
            story.rng = np.random.default_rng([seed, step])
            name = story.pick(STEP_NAMES.split()) if step else "create"
            with about(f"the step {name}"):
                before = parts_of(story.path) if step else []
                story.changed.clear()
                getattr(story, name)()
                if name != "create":
                    after = parts_of(story.path)
                    others = [number for number in range(len(before)) if number not in story.changed]
                    assert all(before[number] == after[number] for number in others), "other HDUs have changed"
                story.judge(np.random.default_rng([seed, step, 1]), step == steps[-1])
    except BaseException as error:
        error.calls = [call() for call in story.calls]
        raise
    finally:
        _native.set_threads(0)


def failure(folder, seed, steps, most):
    """The error of a story, or None."""
    try:
        play(folder, seed, steps, most)
    except KeyboardInterrupt:
        raise
    except BaseException as error:
        return error


def shortest(folder, seed, steps, most):
    """Leave out what is not needed for the error."""
    for fewer in (1, 2, 3, 8, 20):
        if fewer < most and failure(folder, seed, steps, fewer):
            most = fewer
            break
    is_shorter = True
    while is_shorter:
        is_shorter = False
        for step in steps[:0:-1]:
            fewer = [other for other in steps if other != step]
            if failure(folder, seed, fewer, most):
                steps, is_shorter = fewer, True
    return steps, most


@pytest.mark.parametrize("seed", SEEDS)
def test_stories(tmp_path, seed):
    steps, most = list(range(STEPS)), MOST
    if (seed + 1) % 8 == 0:
        most = 1000
    error = failure(tmp_path / "files", seed, steps, most)
    if error is None:
        return
    steps, most = shortest(tmp_path / "files", seed, steps, most)
    error = failure(tmp_path / "files", seed, steps, most) or error
    lines = ["\n", *error.calls, ""]
    lines += [f"play(folder, {seed}, {steps}, {most})", f"{type(error).__name__}: {error}", *error.__notes__]
    pytest.fail("\n    ".join(lines), pytrace=False)


# ---- somebody who reads at the same time ----


CALLS = {
    "table": lambda path, number: _native.Table(path, number).read(),
    "pixels": _native.read_image,
    "header": _native.read_header_string,
    "count": lambda path, number: str(_native.read_num_hdus(path)),
}


def ask(path, name, number):
    """What one of these calls gives, or the error."""
    try:
        found = CALLS[name](path, number)
    except Exception as error:
        # New rows can lie behind the last HDU already. Then there are other reasons why nothing else comes.
        return re.sub(r"(could not move to HDU) \(.*", r"\1", f"{type(error).__name__}: {error}", flags=re.S | re.I)
    seen = hashlib.md5()
    for name, values in found.items() if isinstance(found, dict) else [("", found)]:
        seen.update(name.encode())
        for part in values if isinstance(values, tuple) else [values]:
            seen.update(part.encode() if isinstance(part, str) else np.asarray(part).tobytes())
    return seen.hexdigest()


def read_all_the_time(path, over):
    """Call one function after the other until there is a file with the name `over`. Only new answers count."""
    rng, last, answers = np.random.default_rng(0), {}, []
    while not os.path.exists(over):
        question = list(CALLS)[rng.integers(4)], int(rng.integers(4))
        answer = ask(path, *question)
        if last.get(question) != answer:
            answers.append((*question, answer))
        last[question] = answer
    return answers


# Whoever changes a file leaves a mark there, and whoever opens it waits for the end of the change.
HAS_MARKS = sys.platform == "linux"


class Watched(Story):
    """A story that writes down after each call what every question should give. Without marks, it only has changes that
    nobody sees before they are complete. They happen in a copy, or behind everything that the file has."""

    def __init__(self, folder, most):
        super().__init__(folder, most)
        self.states = []

    def how(self):
        return {} if HAS_MARKS and self.chance(0.8) else {"atomic": True}

    def call(self, name, *args, **options):
        done = super().call(name, *args, **options)
        self.look()
        return done

    def look(self):
        if os.path.exists(self.path):
            self.states.append({(name, number): ask(self.path, name, number) for name in CALLS for number in range(4)})

    def stream(self):
        """Batches change the file itself. Without marks, nobody sees that behind the last row, if there is no heap that
        has to move, and if all that changes in the header is on one page, because pages are written one after the
        other."""
        if HAS_MARKS:
            super().stream()
            self.look()  # Without `close`, the stream has ended only now.
            return
        last = len(self.hdus) - 1
        start, _, _, header = _native.read_places(self.path)[last]
        places = [header.find(name) for name in (b"NAXIS2  =", b"CHECKSUM=", b"DATASUM =")]
        pages = {(start + place) // 4096 for place in places if place >= 0}
        has_rows = isinstance(self.hdus[last], Table) and not any(column.kind for column in self.hdus[last].columns)
        if has_rows and len(pages) == 1 and _native.read_keys(self.path, last, ["PCOUNT"])["PCOUNT"] == 0:
            hdus = self.hdus
            self.any_of = lambda kind: (last, hdus[last])
            super().stream()
            del self.any_of
            self.look()


WATCHED = (
    "append insert update delete append_plain drop rename write_cards delete_key write_sums add_hdus add_odd_table "
)
WATCHED += "add_column copy_hdu create stream stream" + " describe_column write_box write_box" * HAS_MARKS


@pytest.mark.parametrize("who", ["thread", "process"])
def test_somebody_reads_all_the_time(tmp_path, who):
    """They get what the file has before or after each change, in this order, or an error that says that it changes."""
    over, answers = str(tmp_path / "over"), []
    (tmp_path / "files").mkdir()
    story = Watched(tmp_path / "files", MOST)
    story.rng = np.random.default_rng(SEEDS[0])
    story.create()
    if who == "thread":
        reader = threading.Thread(target=lambda: answers.extend(read_all_the_time(story.path, over)))
        reader.start()
    else:
        code = "import json, sys, test_stories as tests\nprint('go', flush=True)\n"
        code += "print(json.dumps(tests.read_all_the_time(*sys.argv[1:])))"
        folders = os.pathsep.join([os.path.dirname(__file__), *sys.path])
        program = [sys.executable, "-c", code, story.path, over]
        reader = subprocess.Popen(program, stdout=subprocess.PIPE, text=True, env=os.environ | {"PYTHONPATH": folders})
        assert reader.stdout.readline() == "go\n"
    try:
        for step in range(8 * max(len(SEEDS), 12)):
            story.rng = np.random.default_rng([SEEDS[0], step])
            getattr(story, story.pick(WATCHED.split()))()
    finally:
        open(over, "w").close()
        if who == "thread":
            reader.join()
        else:
            answers = json.loads(reader.communicate()[0])
    at = 0
    for name, number, answer in answers:
        states = [i for i, state in enumerate(story.states) if state[name, number] == answer]
        later = [i for i in states if i >= at]
        about = f"{name} of HDU {number} is {answer}, as in {states}, after state {at}"
        assert later or "chang" in answer, about
        at = min(later, default=at)
