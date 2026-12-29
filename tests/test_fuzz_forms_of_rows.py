"""Seeded fuzzing of the forms in which rows can come.

The same rows go into a table as lists, tensors, arrays of NumPy, records, and tables of
Arrow, pandas, polars and Astropy: into new tables, in batches, and appended, inserted
and updated, and one column of them for a new or another column. Cells are single values, vectors, or have several axes, some values are
missing, and the texts of a cell are there with zero bytes as well. After every step, the
file has to say what a plain list of rows says. A form can be refused, but then the file
stays as it was.
"""

from __future__ import annotations

import importlib
import itertools
import math
import random

import _fuzz as fuzz
import numpy as np
import pytest
import torch

from torchfits import table

pa = pytest.importorskip("pyarrow")
fits = importlib.import_module("astropy.io.fits")
astropy_table = importlib.import_module("astropy.table")

pytestmark = pytest.mark.fuzz

SOME = {
    "u1": [0, 1, 200, 254],
    "i1": [0, -1, 127, 12],
    "i2": [0, -1, 32767, 12],
    "i4": [0, -7, 2**31 - 1, 5],
    "i8": [0, 2**60 + 1, -(2**60) - 1, 3],
    "u2": [0, 1, 65534, 40000],
    "u4": [0, 9, 2**32 - 2, 2**31],
    "u8": [0, 9, 2**64 - 2, 2**63 + 1],
    "f4": [0.0, -1.5, 1e30, 0.25],
    "f8": [0.1, -1e-300, 1e300, 3.0],
    "?": [True, False, True, False],
    "text": ["", "ab", "a b", "xyzw", " q", "'"],
}
CODES = {"?": "L", "u1": "B", "i2": "I", "i4": "J", "i8": "K", "f4": "E", "f8": "D"}
NULLS = {
    "u1": 255,
    "i1": 77,
    "i2": -99,
    "i4": -99,
    "i8": -99,
    "u2": 65535,
    "u4": 77,
    "u8": 77,
}
SHAPES = [(), (), (2,), (3,), (2, 2), (3, 1), (2, 1, 3)]


# The formats of ASCII tables, which have one number or text in a cell.
FIELDS = {"f4": "E16.8", "f8": "E24.16", **dict.fromkeys(NULLS, "I20")}


class Column:
    def __init__(self, chance, is_ascii=False):
        self.is_ascii = is_ascii
        self.kind = chance.choice(
            [kind for kind in SOME if kind != "?" or not is_ascii]
        )
        self.shape = chance.choice(SHAPES[: 1 if is_ascii else None])
        self.nulls = chance.choice((0, 0, 0.3))
        self.width = chance.choice((4, 5, 9))
        self.count = math.prod(self.shape)

    def __repr__(self):
        return f"{self.kind}{list(self.shape)} nulls={self.nulls} width={self.width}"

    @property
    def schema(self):
        """What a writer has to know that does not see it from the values."""
        if self.kind == "text" and self.is_ascii:
            return {"format": f"A{self.width}"}
        if self.is_ascii and self.kind.startswith("f"):
            return {"tnull": "none"}
        if self.kind == "text":
            dims = ",".join(map(str, (self.width, *reversed(self.shape))))
            dim = {"dim": f"({dims})"} if self.shape else {}
            return {"format": f"{self.width * self.count}A", **dim}
        return {"tnull": NULLS[self.kind]} if self.kind in NULLS else {}

    @property
    def whole_schema(self):
        """The same for values without a type. None for the unsigned integers, which
        have no format of their own."""
        if self.kind == "text":
            return self.schema
        if self.is_ascii:
            return {"format": FIELDS[self.kind], **self.schema}
        if self.kind not in CODES:
            return None
        dims = ",".join(map(str, reversed(self.shape)))
        dim = {"dim": f"({dims})"} if len(self.shape) > 1 else {}
        return {"format": f"{self.count}{CODES[self.kind]}", **dim, **self.schema}

    def cells(self, chance, rows):
        """So many cells as flat lists. None for a null, also for a whole cell."""

        some = SOME[self.kind]
        if self.is_ascii and self.kind in ("i8", "u8"):
            some = [0, 9, 2**53, 3]  # what these tables hold

        def value():
            return None if chance.random() < self.nulls else chance.choice(some)

        return [
            [None] * self.count
            if self.shape and chance.random() < self.nulls / 3
            else [value() for _ in range(self.count)]
            for _ in range(rows)
        ]

    def said(self, cell):
        """A cell as a read returns it."""
        instead = {"text": "", "?": False}.get(self.kind)
        return self.nested([instead if value is None else value for value in cell])

    def nested(self, flat):
        for size in reversed(self.shape[1:]):
            flat = [flat[at : at + size] for at in range(0, len(flat), size)]
        return flat if self.shape else flat[0]


def in_lists(columns, cells, chance):
    whole = {}
    for name, column in columns.items():
        rows = [column.nested(cell) for cell in cells[name]]
        if column.shape and chance.random() < 0.5:
            missing = [set(cell) == {None} for cell in cells[name]]
            rows = [None if gone else row for gone, row in zip(missing, rows)]
        whole[name] = rows
    return whole


def array_of(column, cells):
    flat = list(itertools.chain.from_iterable(cells))
    shape = (len(cells), *column.shape)
    missing = np.array([value is None for value in flat], bool).reshape(shape)
    dtype = f"U{column.width}" if column.kind == "text" else column.kind
    fill = SOME[column.kind][0]
    values = np.array([fill if v is None else v for v in flat], dtype).reshape(shape)
    return values, missing


def in_numpy(columns, cells, chance):
    whole = {}
    for name, column in columns.items():
        values, missing = array_of(column, cells[name])
        if column.kind == "text" and chance.random() < 0.3:
            values = values.astype(object)
            values[missing] = None
        elif column.kind == "text" and chance.random() < 0.3:
            values = np.where(missing, "", values).astype(f"S{column.width}")
        elif missing.any() or chance.random() < 0.2:
            values = np.ma.MaskedArray(values, mask=missing)
        elif chance.random() < 0.2:
            values = values.astype(values.dtype.newbyteorder(">"))
        whole[name] = values
    return whole


def in_arrays(columns, cells, chance):
    """A list of arrays or tensors."""
    whole = in_numpy(columns, cells, random.Random(0))
    for name, column in columns.items():
        if not column.shape or type(whole[name]) is not np.ndarray:
            return None
        if column.kind != "text" and chance.random() < 0.3:
            whole[name] = torch.from_numpy(whole[name])
        whole[name] = list(whole[name])
    return whole


def in_tensors(columns, cells, chance):
    whole = {}
    for name, column in columns.items():
        values, missing = array_of(column, cells[name])
        if column.kind == "text":
            texts = np.where(missing, "", values).astype(f"S{column.width}")
            codes = np.frombuffer(texts.tobytes(), "u1").copy()
            whole[name] = torch.from_numpy(
                codes.reshape(len(values), column.count * column.width)
            )
        elif missing.any():
            return None
        else:
            whole[name] = torch.from_numpy(values)
    return whole


def in_records(columns, cells, chance):
    fields, parts = [], {}
    for name, column in columns.items():
        values, missing = array_of(column, cells[name])
        if missing.any():
            return None
        if column.kind == "text":
            values = values.astype(f"S{column.width}")
        fields.append((name, values.dtype, column.shape))
        parts[name] = values
    records = np.empty(len(next(iter(parts.values()))), fields)
    for name, values in parts.items():
        records[name] = values
    return records


ARROW = {"?": pa.bool_(), "text": pa.string()}


def in_arrow_lists(columns, cells, chance):
    """Lists whose type does not say that all have the same length."""
    return in_arrow(columns, cells, chance, lists=True)


def in_arrow(columns, cells, chance, lists=False):
    before = chance.choice((0, 0, 2))
    whole = {}
    for name, column in columns.items():
        typ = ARROW.get(column.kind) or pa.from_numpy_dtype(np.dtype(column.kind))
        is_open = lists or (column.kind == "text" and chance.random() < 0.3)
        for size in reversed(column.shape):
            typ = pa.list_(typ) if is_open else pa.list_(typ, size)
        rows = [cells[name][0]] * before if cells[name] else []
        rows = [column.nested(cell) for cell in (*rows, *cells[name])]
        if column.shape and chance.random() < 0.5:
            rows = [None if flat_nulls(row) else row for row in rows]
        whole[name] = pa.array(rows, typ)
    made = pa.table(whole)
    made = made.slice(before) if made.num_rows > before else made
    if made.num_rows > 1 and chance.random() < 0.3:
        made = pa.concat_tables([made.slice(0, 1), made.slice(1)])
    return made


def flat_nulls(row):
    return all(map(flat_nulls, row)) if isinstance(row, list) else row is None


def in_pandas(columns, cells, chance):
    pandas = pytest.importorskip("pandas")
    whole = {}
    for name, column in columns.items():
        rows = [column.nested(cell) for cell in cells[name]]
        if column.shape:
            values, missing = array_of(column, cells[name])
            as_arrays = not missing.any() and chance.random() < 0.5
            whole[name] = pandas.Series(
                list(values) if as_arrays else rows, dtype=object
            )
        elif column.kind in ("text", "?") or column.kind.startswith("f"):
            typ = {"text": object, "?": "boolean"}.get(column.kind, column.kind)
            whole[name] = pandas.Series(rows, dtype=typ)
        else:
            typ = np.dtype(column.kind).name.replace("i", "I", 1).replace("uI", "UI")
            whole[name] = pandas.Series(rows, dtype=typ)
    return pandas.DataFrame(whole)


def in_polars(columns, cells, chance):
    polars = pytest.importorskip("polars")
    made = in_arrow(columns, cells, random.Random(0))
    return polars.from_arrow(made)


def in_polars_lists(columns, cells, chance):
    polars = pytest.importorskip("polars")
    return polars.from_arrow(in_arrow_lists(columns, cells, random.Random(0)))


def in_astropy(columns, cells, chance):
    whole = {}
    for name, column in columns.items():
        values, missing = array_of(column, cells[name])
        if missing.any():
            values = astropy_table.MaskedColumn(values, mask=missing)
        whole[name] = values
    return astropy_table.Table(whole)


def in_other_types(columns, cells, chance):
    """Arrays and tensors of a type that is not the one of the column, but holds the
    numbers. NaN takes the place of the missing ones."""
    whole = {}
    for name, column in columns.items():
        numbers = itertools.chain.from_iterable(cells[name])
        numbers = [value for value in numbers if value is not None]
        if column.kind in ("text", "?") or any(v != v for v in numbers):
            whole[name] = in_numpy({name: column}, cells, chance)[name]
            continue
        dtype = chance.choice(
            [kind for kind in fuzz.NUMBERS if fuzz.holds(kind, numbers)]
        )
        values, missing = array_of(column, cells[name])
        values = values.astype(object)
        values[missing] = numbers[0] if numbers else 0
        values = values.astype(dtype)
        if missing.any() and dtype.startswith("f"):
            values[missing] = np.nan
        elif missing.any():
            values = np.ma.MaskedArray(values, mask=missing)
        elif chance.random() < 0.3:
            values = torch.from_numpy(values)
        whole[name] = values
    return whole


FORMS = {
    form.__name__[3:]: form
    for form in (
        in_lists,
        in_numpy,
        in_arrays,
        in_tensors,
        in_records,
        in_arrow,
        in_arrow_lists,
        in_pandas,
        in_polars,
        in_polars_lists,
        in_astropy,
    )
}
# These do for rows of a table that has its types.
OF_ROWS = {**FORMS, "other types": in_other_types}
# What the types of a new table can be taken from.
TYPED = ["numpy", "tensors", "records", "arrow", "polars", "astropy"]


def plain(cell):
    """NaN is how a float is missing."""
    if isinstance(cell, list):
        return [plain(part) for part in cell]
    return None if isinstance(cell, float) and math.isnan(cell) else cell


def check(path, columns, model, story):
    got = table.read(path, shape_cells=True)
    assert got.column_names == list(columns), story
    for name, column in columns.items():
        wanted = [column.said(cell) for cell in model[name]]
        found = got[name].to_pylist()
        if column.kind == "f4":  # (which are float64 in an ASCII table)
            wanted, found = (
                [np.array(cell, "f8").astype("f4").tolist() for cell in cells]
                for cells in (wanted, found)
            )
        wanted, found = ([plain(cell) for cell in cells] for cells in (wanted, found))
        assert found == wanted, (name, column, story)


def rows_of(columns, cells, chance, forms, story):
    """The rows in one of these forms, which can have them."""
    while True:
        form = chance.choice(forms)
        made = OF_ROWS[form](columns, cells, chance)
        if made is not None:
            story[-1] += f" {form}"
            return form, made


def refused(chance, path, change, story, form):
    """Whether the change was refused, which leaves the file as it was."""
    with open(path, "rb") as file:
        before = file.read()
    try:
        change()
    except (TypeError, ValueError) as error:
        story[-1] += f" refused: {type(error).__name__} {error}"
        with open(path, "rb") as file:
            assert file.read() == before, story
        # Those have a type and a place for each null.
        assert form not in TYPED, story
        return True
    return False


def another_column(path, columns, model, chance, story):
    """A new column at any place, or other values for one that is there."""
    count = len(next(iter(model.values())))
    is_new = chance.random() < 0.5
    name = f"n{len(columns)}" if is_new else chance.choice(list(columns))
    is_ascii = next(iter(columns.values())).is_ascii
    column = Column(chance, is_ascii) if is_new else columns[name]
    cells = {name: column.cells(chance, count)}
    story.append(f"{'insert' if is_new else 'replace'} {name} {column}")
    whole = column.whole_schema
    forms = list(FORMS) if whole or not is_new else TYPED
    form, rows = rows_of({name: column}, cells, chance, forms, story)
    if whole and (form not in TYPED or chance.random() < 0.3):
        given = whole
    else:
        given = column.schema if is_new else {}
    at = chance.randint(0, len(columns)) if is_new else list(columns).index(name)

    def change():
        if is_new:
            table.insert_column(path, name, rows[name], index=at, **given)
        else:
            table.replace_column(path, name, rows[name], **given)

    if refused(chance, path, change, story, form):
        return columns, model
    names = [other for other in columns if other != name]
    names.insert(at, name)
    columns, model = {**columns, name: column}, {**model, **cells}
    return {n: columns[n] for n in names}, {n: model[n] for n in names}


def a_story(path, seed, kind="binary"):
    chance = random.Random(seed)
    columns = {
        f"c{i}": Column(chance, kind == "ascii") for i in range(chance.randint(1, 4))
    }
    story = [f"seed {seed}"]
    schema = {name: column.schema for name, column in columns.items() if column.schema}
    forms = TYPED
    whole = {name: column.whole_schema for name, column in columns.items()}
    if None not in whole.values() and chance.random() < 0.5:
        schema, forms = whole, list(FORMS)

    def some(least=0):
        rows = chance.randint(least, 4)
        return {name: column.cells(chance, rows) for name, column in columns.items()}

    model = some(1)
    story.append("write")
    how = chance.choice(("write", "writer"))
    if how == "write":
        _, rows = rows_of(columns, model, chance, forms, story)
        table.write(path, rows, schema=schema, table_type=kind, overwrite=True)
    else:
        with table.writer(path, schema=schema, table_type=kind, overwrite=True) as out:
            out.write(rows_of(columns, model, chance, forms, story)[1])
            for _ in range(chance.randint(0, 3)):
                story.append("batch")
                more = some()
                form, rows = rows_of(columns, more, chance, forms, story)
                out.write(rows)
                model = {name: model[name] + more[name] for name in columns}
    check(path, columns, model, story)
    for _ in range(5):
        count = len(next(iter(model.values())))
        if chance.random() < 0.3:
            columns, model = another_column(path, columns, model, chance, story)
            check(path, columns, model, story)
            continue
        what = chance.choice(("append", "append", "insert", "update"))
        more = some(1 if what == "update" else 0)
        size = len(next(iter(more.values())))
        if what == "update" and size > count:
            continue
        at = chance.randint(0, count - size if what == "update" else count)
        story.append(f"{what} {size} at {at}")
        form, rows = rows_of(columns, more, chance, list(OF_ROWS), story)
        change = {
            "append": lambda: table.append_rows(path, rows),
            "insert": lambda: table.insert_rows(path, rows, row=at),
            "update": lambda: table.update_rows(path, rows, slice(at, at + size)),
        }[what]
        if refused(chance, path, change, story, form):
            continue
        start = count if what == "append" else at
        end = at + size if what == "update" else start
        model = {
            name: model[name][:start] + more[name] + model[name][end:]
            for name in columns
        }
        check(path, columns, model, story)
    return story


@pytest.mark.parametrize("seed", fuzz.seeds(30))
def test_rows_of_ascii_tables(tmp_path, seed):
    a_story(str(tmp_path / "rows.fits"), seed, "ascii")


@pytest.mark.parametrize("seed", fuzz.seeds(60))
def test_rows_in_every_form(tmp_path, seed):
    a_story(str(tmp_path / "rows.fits"), seed)
