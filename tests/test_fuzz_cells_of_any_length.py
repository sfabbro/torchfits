"""Seeded fuzzing of columns whose cells have different lengths (``1PD``, ``QA`` …).

The same cells go into a table as lists, arrays, tensors, and tables of Arrow, pandas and
polars: into new tables, in batches, and appended, inserted and updated, and one column of
them for a new or another column. Some cells are empty or missing, and floating point
numbers can be missing in them. After every step, the file has to say what a plain list of
cells says. A form can be refused, but then the file stays as it was.
"""

from __future__ import annotations

import math
import random

import _fuzz as fuzz
import numpy as np
import pytest
import torch

from torchfits import table

pa = pytest.importorskip("pyarrow")

pytestmark = pytest.mark.fuzz

SOME = {
    "i1": [0, 1, -128, 127],
    "u1": [0, 1, 200, 255],
    "i2": [0, -1, 32767, -32768],
    "u2": [0, 1, 65535, 40000],
    "i4": [0, -7, 2**31 - 1, -(2**31)],
    "u4": [0, 9, 2**32 - 1, 2**31],
    "i8": [0, 2**60 + 1, -(2**60) - 1, 3],
    "u8": [0, 9, 2**64 - 1, 2**63 + 1],
    "f4": [0.0, -1.5, 1e30, 0.25],
    "f8": [0.1, -1e-300, 1e300, 3.0],
    "?": [True, False],
    "text": ["", "ab", "a b", "xyzw" * 9, " q", "'"],
}
CODES = {"?": "L", "u1": "B", "i2": "I", "i4": "J", "i8": "K", "f4": "E", "f8": "D"}


class Column:
    def __init__(self, chance):
        self.kind = chance.choice(list(SOME))
        self.gaps = chance.choice((0, 0.3)) if self.kind[0] == "f" else 0
        self.descriptor = chance.choice("PQ")

    def __repr__(self):
        return f"{self.kind} gaps={self.gaps}"

    @property
    def schema(self):
        """What a writer has to know that does not see it from the cells."""
        if self.kind == "text":
            return {"format": f"1{self.descriptor}A"}
        code = CODES.get(self.kind)
        return {"format": f"1{self.descriptor}{code}"} if code else {}

    def cells(self, chance, rows):
        some = SOME[self.kind]
        if self.kind == "text":
            return [chance.choice((None, *some)) for _ in range(rows)]

        def value():
            return None if chance.random() < self.gaps else chance.choice(some)

        def cell():
            if chance.random() < 0.15:
                return None
            return [value() for _ in range(chance.choice((0, 1, 2, 3, 9)))]

        return [cell() for _ in range(rows)]

    def said(self, cell):
        """A cell as a read returns it."""
        if self.kind == "text":
            return (cell or "").rstrip()
        return cell or []


def has_shape(cells):
    """Whether NumPy would make one array of these cells."""
    return len({None if cell is None else len(cell) for cell in cells}) < 2


def in_lists(columns, cells, chance):
    return {name: list(cells[name]) for name in columns}


def in_arrays(columns, cells, chance):
    whole = {}
    for name, column in columns.items():
        if column.kind == "text":
            whole[name] = np.array(cells[name] or [""], object)[: len(cells[name])]
            continue
        arrays = []
        for cell in cells[name]:
            if cell is None:
                arrays.append(None)
                continue
            fill = [math.nan if one is None else one for one in cell]
            array = np.array(fill, column.kind)
            as_tensor = chance.random() < 0.3 and column.kind != "text"
            arrays.append(torch.from_numpy(array) if as_tensor else array)
        whole[name] = arrays
        if chance.random() < 0.3:
            made = np.empty(len(arrays), object)
            made[:] = arrays if not has_shape(cells[name]) else [None] * len(arrays)
            for at, array in enumerate(arrays):
                made[at] = array
            whole[name] = made
    return whole


def in_other_types(columns, cells, chance):
    """Arrays of types that are not the one of the column, but hold the numbers."""
    whole = {}
    for name, column in columns.items():
        if column.kind in ("text", "?"):
            whole[name] = list(cells[name])
            continue
        arrays = []
        kind = None
        for cell in cells[name]:
            numbers = [one for one in cell or () if one is not None]
            if kind is None or not fuzz.holds(kind, numbers) or chance.random() < 0.2:
                kinds = [kind for kind in fuzz.NUMBERS if fuzz.holds(kind, numbers)]
                kind = chance.choice(kinds)
            if None in (cell or ()) and kind[0] != "f":
                kind = column.kind
            fill = [math.nan if one is None else one for one in cell or ()]
            arrays.append(None if cell is None else np.array(fill, kind))
        whole[name] = arrays
    return whole


def in_arrow(columns, cells, chance):
    before = chance.choice((0, 0, 2))
    whole = {}
    for name, column in columns.items():
        if column.kind == "text":
            typ = chance.choice((pa.string(), pa.large_string()))
        else:
            one = pa.from_numpy_dtype(np.dtype(column.kind))
            typ = chance.choice((pa.list_, pa.large_list))(one)
        rows = [cells[name][0]] * before if cells[name] else []
        whole[name] = pa.array([*rows, *cells[name]], typ)
    made = pa.table(whole)
    made = made.slice(before) if made.num_rows > before else made
    if made.num_rows > 1 and chance.random() < 0.3:
        made = pa.concat_tables([made.slice(0, 1), made.slice(1)])
    return made


def in_pandas(columns, cells, chance):
    pandas = pytest.importorskip("pandas")
    whole = {}
    for name in columns:
        rows = (
            in_arrays(columns, cells, chance)[name] if chance.random() < 0.5 else None
        )
        rows = cells[name] if rows is None else list(rows)
        whole[name] = pandas.Series(rows, dtype=object)
    return pandas.DataFrame(whole)


def in_polars(columns, cells, chance):
    polars = pytest.importorskip("polars")
    return polars.from_arrow(in_arrow(columns, cells, random.Random(0)))


FORMS = {
    form.__name__[3:]: form
    for form in (in_lists, in_arrays, in_arrow, in_pandas, in_polars)
}
# These do for rows of a table that has its types.
OF_ROWS = {**FORMS, "other types": in_other_types}
# What the types of a new table can be taken from.
TYPED = ["arrow", "polars"]


def plain(cell):
    """NaN is how a number is missing."""
    if isinstance(cell, list):
        return [plain(one) for one in cell]
    return None if isinstance(cell, float) and math.isnan(cell) else cell


def check(path, columns, model, story):
    got = table.read(path)
    assert got.column_names == list(columns), story
    for name, column in columns.items():
        wanted = [column.said(cell) for cell in model[name]]
        if column.kind == "f4":
            wanted = [plain(np.array(c, "f8").astype("f4").tolist()) for c in wanted]
        found = [plain(cell) for cell in got[name].to_pylist()]
        assert found == wanted, (name, column, story)


def rows_of(columns, cells, chance, forms, story):
    form = chance.choice(forms)
    story[-1] += f" {form}"
    return form, OF_ROWS[form](columns, cells, chance)


def refused(path, change, story, form):
    """Whether the change was refused, which leaves the file as it was."""
    with open(path, "rb") as file:
        before = file.read()
    try:
        change()
    except (TypeError, ValueError) as error:
        story[-1] += f" refused: {type(error).__name__} {error}"
        with open(path, "rb") as file:
            assert file.read() == before, story
        assert form not in TYPED, story
        return True
    return False


def another_column(path, columns, model, chance, story):
    """A new column at any place, or other cells for one that is there."""
    count = len(next(iter(model.values())))
    is_new = chance.random() < 0.5
    name = f"n{len(columns)}" if is_new else chance.choice(list(columns))
    column = Column(chance) if is_new else columns[name]
    cells = {name: column.cells(chance, count)}
    story.append(f"{'insert' if is_new else 'replace'} {name} {column}")
    forms = list(FORMS) if column.schema else TYPED
    form, rows = rows_of({name: column}, cells, chance, forms, story)
    given = column.schema if is_new or chance.random() < 0.5 else {}
    at = chance.randint(0, len(columns)) if is_new else list(columns).index(name)

    def change():
        if is_new:
            table.insert_column(path, name, rows[name], index=at, **given)
        else:
            table.replace_column(path, name, rows[name], **given)

    if refused(path, change, story, form):
        return columns, model
    names = [other for other in columns if other != name]
    names.insert(at, name)
    columns, model = {**columns, name: column}, {**model, **cells}
    return {n: columns[n] for n in names}, {n: model[n] for n in names}


def a_story(path, seed):
    chance = random.Random(seed)
    columns = {f"c{i}": Column(chance) for i in range(chance.randint(1, 4))}
    story = [f"seed {seed}"]
    schema = {name: column.schema for name, column in columns.items() if column.schema}
    forms = list(FORMS) if len(schema) == len(columns) else TYPED

    def some(least=0):
        rows = chance.randint(least, 4)
        return {name: column.cells(chance, rows) for name, column in columns.items()}

    model = some(1)
    story.append("write")
    if chance.random() < 0.5:
        _, rows = rows_of(columns, model, chance, forms, story)
        table.write(path, rows, schema=schema, overwrite=True)
    else:
        with table.writer(path, schema=schema, overwrite=True) as out:
            out.write(rows_of(columns, model, chance, forms, story)[1])
            for _ in range(chance.randint(0, 3)):
                story.append("batch")
                more = some()
                out.write(rows_of(columns, more, chance, forms, story)[1])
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
        if refused(path, change, story, form):
            continue
        start = count if what == "append" else at
        end = at + size if what == "update" else start
        model = {
            name: model[name][:start] + more[name] + model[name][end:]
            for name in columns
        }
        check(path, columns, model, story)
    return story


@pytest.mark.parametrize("seed", fuzz.seeds(60))
def test_cells_in_every_form(tmp_path, seed):
    a_story(str(tmp_path / "cells.fits"), seed)
